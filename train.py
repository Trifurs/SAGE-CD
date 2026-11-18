"""Train comparable landslide segmentation baselines without inspecting the test set."""
import argparse
import copy
import fcntl
import json
import logging
import math
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import torch
from utils.paths import DEFAULT_CONFIG
from utils.checkpoint import load_model_weights
from utils.engine import CHECKPOINT_VERSION, SELECTION_THRESHOLD, compatibility_signature, execution_identity, experiment_identity, make_criterion, make_dataset, make_loader, make_model, make_scaler, read_checkpoint, restore_rng, rng_state, save_checkpoint, split_protocol, train_epoch, validate_checkpoint, validate_evaluation, validation_iou, objective_config, validate_resume_history
from utils.progress import evaluate
from utils.optim import configure_runtime, build_optimizer, build_scheduler
from utils import config_hash, load_config, resolve_device, save_json, seed_everything
LOGGER = logging.getLogger('sage_cd.train')

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG), help='JSON experiment configuration')
    parser.add_argument('--resume', help='Complete best.pt or last.pt checkpoint')
    parser.add_argument('--epochs', type=int, help='Total epoch budget, including resumed epochs')
    parser.add_argument('--max-batches', type=int, help='Incomplete smoke run: cap both train and validation batches')
    parser.add_argument('--output-dir', help='Override the experiment output directory')
    parser.add_argument('--device', help='Override device, e.g. cpu, cuda, cuda:0')
    return parser.parse_args(argv)

def _validate_options(config, max_batches):
    options = config['model']
    if type(options.get('in_channels')) is not int or options['in_channels'] != 13:
        raise ValueError('Final controlled experiments require 13 tensor slots; use neutral exposure for no susceptibility information')
    width = options.get('base_channels', 32)
    if type(width) is not int or width != 32:
        raise ValueError('Published model widths are fixed; model.base_channels must remain 32')
    if config['data'].get('normalization', 'per_patch_minmax') not in ('per_patch_minmax', 'uint8_scale'):
        raise ValueError('Unsupported data.normalization')
    control = config['data'].get('susceptibility_control')
    if control not in (None, 'mask_matched_neutral'):
        raise ValueError('Unsupported data.susceptibility_control')
    exposure = config['data'].get('susceptibility_exposure')
    if exposure not in (None, 'observed', 'neutral', 'shuffled'):
        raise ValueError('Unsupported data.susceptibility_exposure')
    if exposure is not None and (options['in_channels'] != 13 or control != 'mask_matched_neutral'):
        raise ValueError('Explicit prior exposures require 13 tensor slots and mask_matched_neutral control')
    if control is not None:
        center = config['data'].get('neutral_susceptibility_value')
        if type(center) not in (int, float) or not math.isfinite(center) or abs(center - 0.27659374797433367) > 1e-12:
            raise ValueError('Use the fixed train-only neutral_susceptibility_value')
    training = config['training']
    for key in ('epochs', 'batch_size', 'patience'):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f'training.{key} must be a positive integer')
    if type(training['num_workers']) is not int or training['num_workers'] < 0:
        raise ValueError('training.num_workers must be a nonnegative integer')
    if type(training['seed']) is not int or not 0 <= training['seed'] < 2 ** 32:
        raise ValueError('training.seed must be an integer in 0..2**32-1')
    if type(training.get('amp', True)) is not bool:
        raise ValueError('training.amp must be a boolean')
    if training.get('amp_dtype', 'float16') not in ('float32', 'float16', 'bfloat16'):
        raise ValueError('training.amp_dtype must be float32, float16, or bfloat16')
    minimum_epochs = training.get('min_epochs', 0)
    if type(minimum_epochs) is not int or minimum_epochs < 0:
        raise ValueError('training.min_epochs must be a nonnegative integer')
    minimum_delta = training.get('min_delta', 0.0)
    if type(minimum_delta) not in (int, float) or not math.isfinite(minimum_delta) or minimum_delta < 0:
        raise ValueError('training.min_delta must be finite and nonnegative')
    for key, default, allow_zero in [('lr', None, False), ('weight_decay', None, True), ('pos_weight', 1.0, False), ('grad_clip', 1.0, True)]:
        value = training.get(key, default)
        if key == 'grad_clip' and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (value == 0 and (not allow_zero)):
            raise ValueError(f"training.{key} must be finite and {('nonnegative' if allow_zero else 'positive')}")
    objective = objective_config(config)
    if 'pos_weight' in training and isinstance(config.get('loss'), dict) and ('pos_weight' in config['loss']) and (float(training['pos_weight']) != objective['pos_weight']):
        raise ValueError('training.pos_weight and loss.pos_weight disagree; retain a single shared objective')
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('--max-batches must be positive')

@contextmanager
def _run_lock(directory):
    """A process-scoped lock releases automatically after a crash or SIGKILL."""
    with (directory / '.run.lock').open('a', encoding='utf-8') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another training process owns {directory}') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

def _reserve_directory(run_dir, config, resume, checkpoint):
    same_run = resume and run_dir == Path(resume).expanduser().resolve().parent
    if same_run:
        latest = run_dir / 'last.pt'
        if latest.exists() and read_checkpoint(latest)['epoch'] > checkpoint['epoch']:
            raise FileExistsError('Resuming an earlier checkpoint would overwrite later history; choose a new --output-dir')
        return
    allowed = {'.run.lock', 'run_config.json'}
    if any((path.name not in allowed for path in run_dir.iterdir())):
        raise FileExistsError(f'Experiment directory is not empty: {run_dir}; choose a new --output-dir or --resume')
    prepared = run_dir / 'run_config.json'
    if prepared.exists() and load_config(prepared) != config:
        raise ValueError('Prepared run_config.json differs from this experiment configuration')

def run(args):
    config = copy.deepcopy(load_config(args.config))
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    elif args.max_batches is not None:
        config['training']['epochs'] = 1
    if args.device:
        config['training']['device'] = args.device
    if args.output_dir:
        config['output_dir'] = args.output_dir
    _validate_options(config, args.max_batches)
    smoke = args.max_batches is not None
    base_dir = Path(config['output_dir']).expanduser().resolve()
    checkpoint = read_checkpoint(args.resume, for_resume=True) if args.resume else None
    if checkpoint is not None and checkpoint['incomplete_smoke'] != smoke:
        raise ValueError("Smoke and formal checkpoints cannot be resumed into each other's experiments")
    if smoke:
        run_dir = Path(args.resume).expanduser().resolve().parent if args.resume and (not args.output_dir) else base_dir / 'smoke' / (datetime.now().strftime('%Y%m%d-%H%M%S') + f'-{os.getpid()}')
    else:
        run_dir = base_dir
    config['output_dir'] = str(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with _run_lock(run_dir):
        _reserve_directory(run_dir, config, args.resume, checkpoint)
        metadata = {'status': 'initializing', 'incomplete': True, 'incomplete_smoke': smoke, 'max_batches': args.max_batches, 'config_hash': config_hash(config), 'source_config': str(Path(args.config).resolve()), 'resume_from': args.resume, 'selection': 'validation unique_pixel.iou at fixed threshold 0.5', 'test_set_used': False}
        save_json(run_dir / 'run.json', metadata)
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / 'train.log', encoding='utf-8')], force=True)
        try:
            return _run_reserved(args, config, checkpoint, run_dir, metadata)
        except BaseException as error:
            metadata.update(status='failed', incomplete=True, error=f'{type(error).__name__}: {error}')
            save_json(run_dir / 'run.json', metadata)
            LOGGER.exception('Training failed; resume from last.pt if an epoch completed')
            raise

def _run_reserved(args, config, checkpoint, run_dir, metadata):
    training = config['training']
    smoke = args.max_batches is not None
    seed_everything(int(training['seed']))
    device = torch.device(resolve_device(training.get('device', 'auto')))
    runtime = configure_runtime(config, device)
    amp = runtime['amp_enabled']
    execution = execution_identity(device, amp, amp_dtype=runtime['amp_dtype'], grad_scaler_enabled=runtime['grad_scaler_enabled'])
    metadata.update(device=str(device), amp_enabled=amp, amp_dtype=runtime['amp_dtype_name'], grad_scaler_enabled=runtime['grad_scaler_enabled'], execution=execution, objective=objective_config(config))
    LOGGER.info('Run directory: %s; device=%s; precision=%s; GradScaler=%s; incomplete_smoke=%s', run_dir, device, runtime['amp_dtype_name'], runtime['grad_scaler_enabled'], smoke)
    LOGGER.info('Shared objective: %s', json.dumps(metadata['objective'], sort_keys=True))
    protocol = split_protocol(config)
    if protocol.get('limitation'):
        LOGGER.warning('Split protocol: %s', protocol['limitation'])
    if smoke:
        LOGGER.info('Smoke limits: max_batches=%s per split; not a complete benchmark', args.max_batches)
    train_data = make_dataset(config, 'train', augment=True)
    val_data = make_dataset(config, 'val', augment=False)
    if not len(train_data) or not len(val_data):
        raise ValueError('Training and validation splits must both contain samples')
    datasets = {'train': train_data, 'val': val_data}
    signature = compatibility_signature(config, datasets)
    if checkpoint is not None:
        validate_checkpoint(checkpoint, config, datasets=datasets, resume=True, expected_signature=signature, execution=execution)
        if checkpoint.get('max_batches') != args.max_batches:
            raise ValueError('Resume must use the same --max-batches smoke setting')
    generator = torch.Generator().manual_seed(int(training['seed']))
    train_loader = make_loader(config, train_data, shuffle=True, generator=generator)
    val_generator = torch.Generator().manual_seed(int(training['seed']) + 1)
    val_loader = make_loader(config, val_data, shuffle=False, generator=val_generator)
    model = make_model(config, device)
    criterion = make_criterion(config, device)
    optimizer = build_optimizer(config, model, device)
    scheduler = build_scheduler(config, optimizer)
    scaler = make_scaler(runtime['grad_scaler_enabled'])
    start_epoch, best_epoch, best_iou, stale_epochs, patience_best = (1, 0, None, 0, None)
    history = []
    if checkpoint is not None:
        load_model_weights(model, checkpoint)
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        scaler.load_state_dict(checkpoint['scaler_state'])
        start_epoch = checkpoint['epoch'] + 1
        best_epoch, best_iou = (checkpoint['best_epoch'], checkpoint['best_val_unique_iou'])
        stale_epochs = checkpoint['stale_epochs']
        patience_best = validate_resume_history(checkpoint)['patience_best']
        history = copy.deepcopy(checkpoint['history'])
        if int(training['epochs']) < start_epoch:
            raise ValueError(f'Resume needs --epochs at least {start_epoch}; budget is a total, not additional epochs')
        if best_epoch:
            source_best = Path(args.resume).expanduser().resolve().parent / 'best.pt'
            if checkpoint['epoch'] == best_epoch:
                prior_best = checkpoint
            elif source_best.exists():
                prior_best = read_checkpoint(source_best)
                validate_checkpoint(prior_best, config, datasets=datasets, resume=True, expected_signature=signature, execution=execution)
                if prior_best['epoch'] != best_epoch or prior_best['best_val_unique_iou'] != best_iou or prior_best['history'] != history[:best_epoch]:
                    raise ValueError('Source best.pt does not match resumed history; retain its matching best.pt')
            else:
                raise ValueError('Resuming last.pt requires the matching source best.pt')
            save_checkpoint(run_dir / 'best.pt', prior_best)
        restore_rng(checkpoint['rng_state'], generator)
        if 'validation_generator' not in checkpoint:
            raise ValueError('Cannot resume: checkpoint missing validation_generator RNG state')
        val_generator.set_state(checkpoint['validation_generator'].cpu())
        LOGGER.info('Resuming epoch %d; best validation unique-pixel IoU=%s', start_epoch, best_iou)
    save_json(run_dir / 'config.json', config)
    metadata.update(status='running', parameters=sum((parameter.numel() for parameter in model.parameters())), trainable_parameters=sum((parameter.numel() for parameter in model.parameters() if parameter.requires_grad)), train_samples=len(train_data), val_samples=len(val_data), split_protocol=protocol, experiment=experiment_identity(config, signature, execution))
    if config['data'].get('susceptibility_control'):
        metadata['input_control'] = dict(optical_information_channels=12, susceptibility_information=config['model']['in_channels'] == 13, tensor_channels=train_data.in_channels, prior_mode=train_data.prior_mode, neutral_value=train_data.neutral_susceptibility_value, invalid_prior_value=0)
        if config['data'].get('susceptibility_exposure') is not None:
            metadata['input_control'].update(susceptibility_information=train_data.susceptibility_exposure != 'neutral', susceptibility_exposure=train_data.susceptibility_exposure, prior_mode=train_data.susceptibility_exposure, validity_and_strata_source='observed_susceptibility', observed_prior_used_for_validity_and_strata=True)
        LOGGER.info('Source/tensor channel control: %s', json.dumps(metadata['input_control'], sort_keys=True))
    save_json(run_dir / 'run.json', metadata)
    stop_reason = 'epoch_budget'
    final_state = None
    for epoch in range(start_epoch, int(training['epochs']) + 1):
        train_data.set_epoch(epoch)
        epoch_lr = float(optimizer.param_groups[0]['lr'])
        losses = train_epoch(model, train_loader, optimizer, criterion, device, scaler, amp, training.get('grad_clip', 1.0), max_batches=args.max_batches, amp_dtype=runtime['amp_dtype'])
        val_metrics = evaluate(model, val_loader, device, threshold=SELECTION_THRESHOLD, max_batches=args.max_batches)
        validate_evaluation(val_metrics, len(val_data), allow_partial=smoke)
        score = validation_iou(val_metrics)
        stalled = losses['optimizer_steps'] == 0
        improved = not stalled and (best_iou is None or score > best_iou)
        meaningful = not stalled and (patience_best is None or score > patience_best + float(training.get('min_delta', 0.0)))
        if not stalled:
            scheduler.step(score)
            if improved:
                best_iou, best_epoch = (score, epoch)
            if meaningful:
                patience_best, stale_epochs = (score, 0)
            else:
                stale_epochs += 1
        else:
            LOGGER.warning('epoch=%d had no optimizer updates; scaler=%s; excluded from model selection and scheduler', epoch, scaler.get_scale())
        history.append({'epoch': epoch, 'train_loss': losses, 'validation': val_metrics, 'lr': epoch_lr, 'next_lr': optimizer.param_groups[0]['lr'], 'best': improved, 'stalled': stalled, 'meaningful_improvement': meaningful, 'incomplete_smoke': smoke})
        final_state = {'checkpoint_version': CHECKPOINT_VERSION, 'epoch': epoch, 'architecture': copy.deepcopy(config['model']), 'config': copy.deepcopy(config), 'config_hash': config_hash(config), 'signature': signature, 'execution': execution, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(), 'scaler_state': scaler.state_dict(), 'rng_state': rng_state(generator), 'validation_generator': val_generator.get_state(), 'best_epoch': best_epoch, 'best_val_unique_iou': best_iou, 'stale_epochs': stale_epochs, 'patience_best': patience_best, 'history': history, 'incomplete_smoke': smoke, 'max_batches': args.max_batches, 'selection_split': 'val', 'threshold': SELECTION_THRESHOLD, 'selection_run': {'status': 'running', 'completed_epoch': epoch, 'epochs_budget': int(training['epochs']), 'best_epoch': best_epoch}}
        save_checkpoint(run_dir / 'last.pt', final_state)
        if improved:
            save_checkpoint(run_dir / 'best.pt', final_state)
        save_json(run_dir / 'history.json', history)
        metadata.update(last_epoch=epoch, best_epoch=best_epoch, best_val_unique_iou=best_iou, patience_best=patience_best, stale_epochs=stale_epochs, stalled_epochs=sum((row['stalled'] for row in history)))
        save_json(run_dir / 'run.json', metadata)
        component_names = sorted(set(losses) & {'bce'})
        components = ' '.join((f'{name}={losses[name]:.6f}' for name in component_names))
        LOGGER.info('epoch=%d/%d loss=%.6f %s val_unique_iou=%.6f best=%s%s lr=%.3g next_lr=%.3g patience=%d/%d min_epochs=%d precision=%s throughput=%.2f samples/s peak_GPU=%.1fMiB', epoch, int(training['epochs']), losses['total'], components, score, best_iou, ' *' if improved else '', epoch_lr, optimizer.param_groups[0]['lr'], stale_epochs, int(training['patience']), int(training.get('min_epochs', 0)), runtime['amp_dtype_name'], losses.get('samples_per_second', 0.0), losses.get('peak_cuda_allocated_bytes', 0) / 1024 ** 2)
        if losses.get('prior_diagnostics'):
            LOGGER.info('Prior diagnostics: %s', json.dumps(losses['prior_diagnostics'], sort_keys=True))
        if epoch >= int(training.get('min_epochs', 0)) and stale_epochs >= int(training['patience']):
            stop_reason = 'early_stopping'
            break
    if not best_epoch:
        raise RuntimeError('No epoch performed a successful optimizer update; last.pt retains scaler/RNG state for recovery')
    selection_run = {'status': 'incomplete_smoke' if smoke else 'complete', 'completed_epoch': final_state['epoch'], 'epochs_budget': int(training['epochs']), 'best_epoch': best_epoch, 'best_val_unique_iou': best_iou, 'stop_reason': stop_reason}
    final_state['selection_run'] = copy.deepcopy(selection_run)
    save_checkpoint(run_dir / 'last.pt', final_state)
    best_state = read_checkpoint(run_dir / 'best.pt')
    best_state['selection_run'] = copy.deepcopy(selection_run)
    save_checkpoint(run_dir / 'best.pt', best_state)
    metadata.update(status='incomplete_smoke' if smoke else 'complete', incomplete=smoke, stop_reason=stop_reason)
    save_json(run_dir / 'run.json', metadata)
    return {'output_dir': str(run_dir), **metadata}

def main(argv=None):
    result = run(parse_args(argv))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
if __name__ == '__main__':
    main()
