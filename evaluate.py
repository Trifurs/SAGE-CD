"""Evaluate validation-selected weights at threshold .5; never fit a threshold."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import torch
from utils import resolve_device, save_json, seed_everything
from utils.paths import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_ROOT
from utils.engine import (read_checkpoint, inference_config, validate_checkpoint, make_model,
                         make_dataset, make_loader, validate_evaluation, execution_identity)
from utils.checkpoint import load_model_weights
from utils.optim import configure_runtime
from utils.progress import evaluate

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    p.add_argument('--config', help='Optional explicit config; default uses the recorded protocol')
    p.add_argument('--split', choices=['train','val','test'], default='val')
    p.add_argument('--device')
    p.add_argument('--output', help='JSON result path')
    p.add_argument('--max-batches', type=int)
    p.add_argument('--allow-incomplete-checkpoint', action='store_true')
    p.add_argument('--fast-inference', action='store_true')
    a = p.parse_args(argv)
    if a.max_batches is not None and a.max_batches < 1:
        p.error('--max-batches must be positive')
    state = read_checkpoint(a.checkpoint)
    config = inference_config(state, a.config)
    complete = state['selection_run']['status'] == 'complete' and not state.get('incomplete_smoke')
    if not complete and not a.allow_incomplete_checkpoint:
        raise ValueError('Checkpoint selection is incomplete; allow it explicitly only for smoke verification')
    seed_everything(config['training']['seed'])
    device = resolve_device(a.device or config['training']['device'])
    config['training']['device'] = str(device)
    configure_runtime(config, device)
    validate_checkpoint(state, config)
    model = load_model_weights(make_model(config, device), state).eval()
    if a.fast_inference:
        from models import FastSAGECDInference
        model = FastSAGECDInference(model)
    dataset = make_dataset(config, a.split)
    metrics = evaluate(model, make_loader(config, dataset), device, max_batches=a.max_batches)
    validate_evaluation(metrics, len(dataset), allow_partial=a.max_batches is not None)
    report = dict(metrics=metrics, complete=complete and metrics['complete'],
                  checkpoint=str(Path(a.checkpoint).resolve()), checkpoint_sha256=state['_checkpoint_sha256'],
                  selected_epoch=state['epoch'], threshold=.5, split=a.split, model=config['model'],
                  seed=config['training']['seed'], config=config, execution=execution_identity(device,False),
                  inference_backend=('direct_jacobi' if a.fast_inference else
                                     'original_coupled' if config['model']['name']=='sage_cd' else 'original_model'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'-'+uuid4().hex[:8]
    output = Path(a.output) if a.output else DEFAULT_OUTPUT_ROOT/'evaluations'/stamp/f'{a.split}.json'
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing evaluation: '+str(output))
    save_json(output, report)
    unique = metrics['unique_pixel']
    print(f"{a.split}: IoU={unique['iou']:.8f}, F1={unique['f1']:.8f}; samples={metrics['evaluated_samples']}; output={output}", flush=True)
    return report

if __name__ == '__main__':
    main()
