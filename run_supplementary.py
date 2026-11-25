"""Run a frozen, resumable supplementary evidence and training campaign.

All scientific choices are saved before execution. Existing selected endpoints
are reused; new runs use the common training recipe and validation selection.
Machine paths and generated artifacts belong in the private output directory.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
from uuid import uuid4

from utils import load_config
from utils.paths import PROJECT_ROOT, DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT, DEFAULT_TRUST_MANIFEST

SEEDS = (42, 123, 2026, 3407, 777)
MODELS = ('sage_cd', 'cdmamba', 'smow_net', 'snunet_cd', 'changevit', 'ussfcnet',
          'cfnet', 'dmlcdnet', 'fc_ef', 'fc_siam_conc', 'bit', 'fc_siam_diff')
TERMINAL = {'complete', 'failed', 'blocked'}
_VERIFIED_CHECKPOINTS = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_sha256(path):
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in _VERIFIED_CHECKPOINTS:
        _VERIFIED_CHECKPOINTS[key] = sha256(path)
    return _VERIFIED_CHECKPOINTS[key]


def training_conditions(baseline, existing):
    """One-factor sensitivity plus the missing cells of the 2^3 factorial."""
    present = {(r['model'], r['exposure'], r['seed']) for r in existing}
    conditions = []
    for model in MODELS[1:]:
        for seed in SEEDS:
            if (model, 'neutral', seed) not in present:
                cfg = copy.deepcopy(baseline)
                cfg['model'] = {'name': model, 'in_channels': 13}
                cfg['data']['susceptibility_exposure'] = 'neutral'
                conditions.append((f'neutral/{model}', seed, cfg))
    for flags in itertools.product((False, True), repeat=3):
        # Full and the three single deletions are already frozen endpoints.
        if sum(flags) >= 2:
            continue
        opts = dict(zip(('enable_jdr', 'enable_oagi', 'enable_lrbp'), flags))
        name = 'factorial/' + ''.join(str(int(x)) for x in flags)
        for seed in SEEDS:
            cfg = copy.deepcopy(baseline)
            cfg['model']['study_options'] = opts
            conditions.append((name, seed, cfg))
    axes = {'jdr_window': (3, 7), 'graph_steps': (0, 1, 2, 8),
            'graph_neighbors': (4,), 'lrbp_basis_count': (4, 12),
            'lrbp_bandwidth': (.1, .25)}
    for axis, values in axes.items():
        for value in values:
            for seed in SEEDS:
                cfg = copy.deepcopy(baseline)
                cfg['model']['study_options'] = {axis: value}
                conditions.append((f'sensitivity/{axis}/{value:g}', seed, cfg))
    for probability in (0., .1, .5, .75):
        for seed in SEEDS:
            cfg = copy.deepcopy(baseline)
            cfg['data']['training_prior_dropout_probability'] = probability
            conditions.append((f'prior_dropout/{probability:g}', seed, cfg))
    return conditions


def build_plan(index, directory, data_root, trust_manifest, device='cuda:0'):
    from utils.checkpoint import canonical_architecture
    directory = Path(directory).resolve()
    baseline = load_config(PROJECT_ROOT / 'configs/reference.json')
    baseline['data']['root'] = str(Path(data_root).resolve())
    baseline['output_root'] = str(directory)
    baseline['training']['device'] = device
    old = []
    for row in index['runs']:
        architecture = canonical_architecture({'name': row['model'], 'in_channels': 13})
        old.append({'key': 'existing/' + row['key'], 'condition': 'existing/' + row['condition'],
                    'model': architecture['name'], 'exposure': row['exposure'], 'seed': row['seed'],
                    'checkpoint': str(Path(row['checkpoint']).resolve()),
                    'checkpoint_sha256': row['checkpoint_sha256'], 'origin': 'existing',
                    'history': row.get('history'), 'selected_epoch': row.get('selected_epoch')})
    identities = [(r['model'], r['exposure'], r['seed']) for r in old]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate existing model/exposure/seed endpoints')
    required = {(model, 'observed', seed) for model in MODELS for seed in SEEDS}
    if not required.issubset(set(identities)):
        raise ValueError('The existing index must include all 12 observed models and five seeds')
    endpoints = list(old)
    for condition, seed, cfg in training_conditions(baseline, old):
        key = f'new/{condition}/seed{seed}'
        run = directory / 'training' / condition / f'seed{seed}'
        cfg['training']['seed'] = seed
        cfg['output_dir'] = str(run)
        cfg['model'] = canonical_architecture(cfg['model'])
        endpoints.append(dict(key=key, condition='new/' + condition, seed=seed,
                              model=cfg['model']['name'], exposure=cfg['data']['susceptibility_exposure'],
                              config=cfg, checkpoint=str(run / 'best.pt'), origin='new'))
    for endpoint in endpoints:
        endpoint['evidence_directory'] = str(directory / 'evidence' / endpoint['key'])
    tasks = []

    def add(key, kind, endpoint=None, dependencies=(), **kwargs):
        task = dict(key=key, kind=kind, status='pending', dependencies=list(dependencies), **kwargs)
        if endpoint:
            task['endpoint'] = endpoint['key']
        tasks.append(task)
        return key

    audit = add('audit', 'audit')

    def endpoint_tasks(row):
        deps = [audit]
        if row['origin'] == 'new':
            train = add('train/' + row['key'], 'train', row, deps)
            deps = [add('validation/' + row['key'], 'validation', row, [train])]
        add('evidence/' + row['key'], 'evidence', row, deps)

    # Start with a real new run so progress immediately includes training.
    new = sorted((r for r in endpoints if r['origin'] == 'new'),
                 key=lambda r: (SEEDS.index(r['seed']), r['condition']))
    first = next(r for r in new if r['condition'] == 'new/neutral/fc_ef' and r['seed'] == 42)
    endpoint_tasks(first)
    observed = sorted((r for r in old if r['model'] in MODELS and r['exposure'] == 'observed'),
                      key=lambda r: (SEEDS.index(r['seed']), MODELS.index(r['model'])))
    for row in observed:
        endpoint_tasks(row)
        if row['model'] == 'sage_cd':
            add('mechanism/' + row['key'], 'mechanism', row, [audit])
        if row['seed'] == 42:
            add('resources/' + row['model'], 'resources', row, [audit])
            add('training_profile/' + row['model'], 'training_profile', row, [audit])
        add('stress/' + row['key'], 'stress', row, ['evidence/' + row['key']])
    done = {r['key'] for r in observed}
    for row in old:
        if row['key'] not in done:
            endpoint_tasks(row)
    for row in new:
        if row['key'] != first['key']:
            endpoint_tasks(row)
    grouped = defaultdict(list)
    for row in endpoints:
        grouped[row['condition']].append(row)
    for condition, rows in grouped.items():
        if sorted(r['seed'] for r in rows) != sorted(SEEDS):
            raise ValueError('Every condition requires exactly five seeds: ' + condition)
        add('aggregate/' + condition, 'aggregate', dependencies=['evidence/' + r['key'] for r in rows],
            condition=condition, inputs=[r['evidence_directory'] for r in rows])
    add('summary', 'summary', dependencies=[])  # Also report failures; never hide partial completion.
    return dict(schema_version=1, name='supplementary-evidence-v1', directory=str(directory),
                created_at=datetime.now(timezone.utc).isoformat(), status='prepared',
                data_root=str(Path(data_root).resolve()), trust_manifest=str(Path(trust_manifest).resolve()),
                device=device, seeds=list(SEEDS), models=list(MODELS), endpoints=endpoints, tasks=tasks,
                scientific_protocol=dict(selection='validation unique-pixel IoU at threshold 0.5',
                    test_threshold=.5, primary_split='existing random overlapping patch split',
                    training_recipe='unchanged common masked BCE / AdamW / BF16 recipe',
                    stress='fixed weights; no stress-based model or threshold selection',
                    sensitivity='one-factor-at-a-time, five seeds; no test tuning',
                    precision='original coupled FP32 inference with recorded TF32 policy',
                    inference_context='original 256x256 patches; mean overlapping probabilities before threshold',
                    seed_interpretation='optimizer repetitions, not geographic repetitions'),
                pending_inputs=[
                    dict(experiment='same-region unfiltered natural-background evaluation',
                         reason='A provenance- and pixel-verified unfiltered input package with exhaustive or independently audited labels is not yet available to this campaign.'),
                    dict(experiment='terrain-prior preparation sensitivity',
                         reason='Candidate DEM caches require historical-source and baseline-prior reconstruction verification before use.'),
                    dict(experiment='land-cover-specific false-positive taxonomy',
                         reason='Independent land-cover or manual error labels are absent.')],
                excluded=['independent spatial generalization', 'cross-event generalization'],
                counts=dict(existing_endpoints=len(old), new_training_endpoints=len(new),
                            evidence_exports=len(endpoints), fixed_weight_stress_evaluations=len(observed)*23,
                            resource_cases=12*12, training_profiles=12, tasks=len(tasks)))


def freeze_source(directory, trust_manifest):
    """Freeze public source without copying local data, checkpoints or Git history."""
    snapshot = Path(directory) / 'source_snapshot'
    snapshot.mkdir(parents=True, exist_ok=False)
    manifest = {}
    folders = ('models', 'datasets', 'losses', 'metrics', 'utils', 'compare', 'third_party', 'configs', 'tools')
    files = [p for folder in folders for p in (PROJECT_ROOT / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pt', '.pth')]
    files += [p for p in PROJECT_ROOT.iterdir() if p.is_file() and (p.suffix == '.py' or p.name.startswith('requirements'))]
    for path in sorted(set(files)):
        target = snapshot / path.relative_to(PROJECT_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[str(path.relative_to(PROJECT_ROOT))] = sha256(target)
    manifest_path = Path(directory) / 'assets/trusted_checkpoints.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trust_manifest, manifest_path)
    save_json(Path(directory) / 'source_manifest.json', manifest)
    return str(snapshot), str(manifest_path)


def verify_snapshot(state):
    snapshot = Path(state['source_snapshot'])
    for name, expected in read_json(Path(state['directory']) / 'source_manifest.json').items():
        if sha256(snapshot / name) != expected:
            raise ValueError('Frozen source bytes changed: ' + name)
    if sha256(state['trust_manifest']) != state['trust_manifest_sha256']:
        raise ValueError('Frozen checkpoint trust manifest changed')


def task_command(state, task):
    out = Path(state['directory'])
    endpoint = next((r for r in state['endpoints'] if r['key'] == task.get('endpoint')), None)
    root = Path((endpoint or {}).get('worker_snapshot', state['source_snapshot']))
    prefix = [state['python'], '-u']
    common = ['--checkpoint', endpoint['checkpoint'], '--data-root', state['data_root'],
              '--device', state['device']] if endpoint else []
    kind = task['kind']
    if kind == 'train':
        run = Path(endpoint['config']['output_dir'])
        run.mkdir(parents=True, exist_ok=True)
        config = run / 'run_config.json'
        if config.exists() and read_json(config) != endpoint['config']:
            raise ValueError('Training configuration changed after preparation')
        save_json(config, endpoint['config'])
        command = prefix + [str(root / 'train.py'), '--config', str(config)]
        if (run / 'last.pt').exists():
            command += ['--resume', str(run / 'last.pt')]
        elif any(p.name not in ('run_config.json', '.run.lock') for p in run.iterdir()):
            # No valid optimizer state: preserve the abandoned attempt, do not overwrite it.
            abandoned = run.with_name(run.name + '-abandoned-' + uuid4().hex[:8])
            run.rename(abandoned)
            run.mkdir()
            save_json(config, endpoint['config'])
        return command
    if kind == 'validation':
        return prefix + [str(root / 'evaluate.py'), '--checkpoint', endpoint['checkpoint'],
                         '--split', 'val', '--device', state['device'],
                         '--output', str(out / 'validation' / endpoint['key'] / 'metrics.json')]
    if kind == 'evidence':
        return prefix + [str(root / 'tools/supplement_evidence.py'), 'export'] + common + [
            '--split', 'test', '--output', endpoint['evidence_directory'],
            '--assets-root', str(out / 'assets/spatial'), '--trust-manifest', state['trust_manifest'],
            '--condition', endpoint['condition']]
    if kind == 'aggregate':
        return prefix + [str(root / 'tools/supplement_evidence.py'), 'aggregate', '--inputs', *task['inputs'],
                         '--output', str(out / 'aggregate' / task['condition']), '--expected-seeds', *map(str, SEEDS)]
    if kind == 'mechanism':
        return prefix + [str(root / 'tools/supplement_mechanism.py')] + common + [
            '--split', 'test', '--output', str(out / 'mechanism' / endpoint['key']),
            '--trust-manifest', state['trust_manifest']]
    if kind in ('stress', 'resources', 'training_profile'):
        return prefix + [str(root / 'tools/supplement_stress.py')] + common + [
            '--split', 'test', '--output', str(out / kind / endpoint['key']),
            '--trust-manifest', state['trust_manifest']] + (
                ['--resources-only'] if kind == 'resources' else ['--profile-training'] if kind == 'training_profile' else [
                '--cache-base', '--resume', '--observed-export', endpoint['evidence_directory']])
    raise ValueError('No subprocess for task kind ' + kind)


def result_file(state, task):
    """Each worker owns an explicit completion marker; log presence is insufficient."""
    out = Path(state['directory'])
    row = next((r for r in state['endpoints'] if r['key'] == task.get('endpoint')), None)
    return {'train': Path(row['checkpoint']) if row else None,
            'validation': out / 'validation' / task.get('endpoint', '') / 'metrics.json',
            'evidence': Path(row['evidence_directory']) / 'manifest.json' if row else None,
            'aggregate': out / 'aggregate' / task.get('condition', '') / 'manifest.json',
            'stress': out / 'stress' / task.get('endpoint', '') / 'manifest.json',
            'resources': out / 'resources' / task.get('endpoint', '') / 'manifest.json',
            'training_profile': out / 'training_profile' / task.get('endpoint', '') / 'manifest.json',
            'mechanism': out / 'mechanism' / task.get('endpoint', '') / 'manifest.json'}.get(task['kind'])


def check_result(state, task):
    marker = result_file(state, task)
    if marker is None:
        return
    if not marker.is_file():
        raise FileNotFoundError('Worker did not produce its completion marker: ' + str(marker))
    if task['kind'] == 'train':
        from utils import config_hash
        from utils.checkpoint import load_checkpoint
        from utils.engine import validate_checkpoint
        meta = read_json(marker.parent / 'run.json')
        if meta.get('status') != 'complete' or meta.get('incomplete_smoke'):
            raise ValueError('Training endpoint is incomplete')
        row = next(r for r in state['endpoints'] if r['key'] == task['endpoint'])
        checksum = checkpoint_sha256(marker)
        if row.get('checkpoint_sha256') and row['checkpoint_sha256'] != checksum:
            raise ValueError('A completed selected checkpoint has changed: ' + row['key'])
        expected = copy.deepcopy(row['config'])
        selected = load_checkpoint(marker)
        if (selected['config'] != expected or meta.get('config_hash') != config_hash(expected)
                or selected.get('incomplete_smoke') or selected['selection_run']['status'] != 'complete'
                or selected['epoch'] != selected['selection_run']['best_epoch']):
            raise ValueError('Selected checkpoint does not match its planned configuration and best epoch')
        validate_checkpoint(selected, expected, verify_data=False)
        row['checkpoint_sha256'] = checksum
        row['history'] = str(marker.parent / 'history.json')
    else:
        report = read_json(marker)
        if not (report.get('status') == 'complete' or report.get('complete') is True):
            raise ValueError('Worker completion marker is incomplete: ' + str(marker))
        if task['kind'] in ('evidence', 'validation', 'stress', 'resources', 'training_profile', 'mechanism'):
            row = next(r for r in state['endpoints'] if r['key'] == task['endpoint'])
            recorded = report.get('checkpoint_sha256')
            if not recorded or recorded != row.get('checkpoint_sha256') or recorded != checkpoint_sha256(row['checkpoint']):
                raise ValueError('Result does not match the selected checkpoint: ' + str(marker))
        for name, checksum in report.get('files', {}).items():
            path = (marker.parent / name).resolve()
            if not path.is_relative_to(marker.parent.resolve()) or sha256(path) != checksum:
                raise ValueError('Completed artifact changed: ' + str(path))
        if task['kind'] == 'mechanism':
            for record in report.get('cases', []):
                if sha256(marker.parent / record['npz']) != record['sha256']:
                    raise ValueError('Completed mechanism array changed')


def summary(state):
    tasks = state['tasks']
    counts = Counter(t['status'] for t in tasks)
    active = next((t for t in tasks if t['status'] == 'running'), None)
    text = (f"TOTAL {counts['complete']}/{len(tasks)} ({100*counts['complete']/max(1,len(tasks)):.1f}%)"
            f" | suite={state['status']} | failed={counts['failed']} | blocked={counts['blocked']}")
    training = [t for t in tasks if t['kind'] == 'train']
    text += f" | training={sum(t['status']=='complete' for t in training)}/{len(training)}"
    if active:
        text += ' | active=' + active['key']
        if active['kind'] == 'train':
            row = next(r for r in state['endpoints'] if r['key'] == active['endpoint'])
            metadata = Path(row['config']['output_dir']) / 'run.json'
            if metadata.exists():
                run = read_json(metadata)
                text += f" | epoch={run.get('last_epoch', 0)}/{row['config']['training']['epochs']}"
                text += f" | val_best={run.get('best_val_unique_iou')}"
    return text


def audit(state):
    from utils.engine import data_identity, split_protocol
    verify_snapshot(state)
    existing = [r for r in state['endpoints'] if r['origin'] == 'existing']
    for i, row in enumerate(existing, 1):
        if checkpoint_sha256(row['checkpoint']) != row['checkpoint_sha256']:
            raise ValueError('Existing checkpoint SHA256 mismatch: ' + row['key'])
        print(f"AUDIT checkpoint {i}/{len(existing)} {row['key']}", flush=True)
    config = next(r['config'] for r in state['endpoints'] if r['origin'] == 'new')
    report = dict(status='complete', selected_checkpoint_count=len(existing),
                  data_identity=data_identity(config), split_protocol=split_protocol(config),
                  pending_inputs=state['pending_inputs'], excluded=state['excluded'])
    save_json(Path(state['directory']) / 'audit.json', report)


def summarize_results(state):
    """Index genuine outputs, histories and outstanding inputs without filling gaps."""
    rows = []
    for endpoint in state['endpoints']:
        marker = Path(endpoint['evidence_directory']) / 'manifest.json'
        row = {k: endpoint.get(k) for k in ('key', 'condition', 'model', 'exposure', 'seed',
                                           'checkpoint', 'checkpoint_sha256', 'origin', 'history')}
        if marker.is_file():
            manifest = read_json(marker)
            metrics = marker.parent / manifest.get('metrics_file', 'metrics.json')
            row['manifest'] = str(marker)
            if metrics.is_file():
                row['metrics'] = read_json(metrics)
        rows.append(row)
    out = Path(state['directory'])
    save_json(out / 'results_index.json',
              dict(status='complete' if all(t['status']=='complete' for t in state['tasks'] if t['kind']!='summary') else 'partial',
                   endpoints=rows, counts=state['counts'], pending_inputs=state['pending_inputs'],
                   artifacts=[dict(key=t['key'], kind=t['kind'], status=t['status'],
                                   result=str(result_file(state,t)) if result_file(state,t) else None,
                                   log=t.get('log')) for t in state['tasks']],
                   failed=[t for t in state['tasks'] if t['status'] in ('failed', 'blocked')]))
    write_summary_tables(state, rows)


def write_summary_tables(state, rows):
    """Keep individual seeds, sample SD and negative paired effects visible."""
    out = Path(state['directory']) / 'tables'
    out.mkdir(parents=True, exist_ok=True)

    def write(name, records, fields):
        path = out / name
        with path.with_suffix('.tmp').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        path.with_suffix('.tmp').replace(path)

    metrics = ('iou','f1','precision','recall','miou','accuracy','average_precision',
               'brier_score','negative_log_likelihood','ece')
    individual = []
    grouped = defaultdict(list)
    observed, neutral, factorial = {}, {}, {}
    for row in rows:
        report = row.get('metrics')
        if not report:
            continue
        record = {key:row.get(key) for key in ('key','condition','model','exposure','seed')}
        for name in metrics:
            record[name] = report.get('unique_pixel',{}).get(name, report.get('probability',{}).get(name))
        individual.append(record)
        grouped[row['condition']].append(record)
        if row['origin']=='existing' and row['model'] in MODELS and row['exposure']=='observed':
            observed[row['model'], row['seed']] = record
        if row['model'] in MODELS and row['exposure']=='neutral':
            neutral[row['model'], row['seed']] = record
        flags = None
        if row['origin']=='existing' and row['model']=='sage_cd' and row['exposure']=='observed':
            flags = (1,1,1)
        elif row['origin']=='existing' and row['model'].startswith('sage_cd_delete_'):
            flags = tuple(int(row['model']!='sage_cd_delete_'+name) for name in ('jdr','oagi','lrbp'))
        elif row['condition'].startswith('new/factorial/'):
            flags = tuple(map(int,row['condition'].rsplit('/',1)[-1]))
        if flags is not None:
            factorial[row['seed'],flags] = record
    write('endpoint_summary.csv',individual,['key','condition','model','exposure','seed',*metrics])
    summaries = []
    for condition, records in grouped.items():
        summary_row = dict(condition=condition,n=len(records),
                           complete_five_seeds=set(r['seed'] for r in records)==set(SEEDS))
        for name in metrics:
            values = [r[name] for r in records if r[name] is not None]
            summary_row[name+'_n'] = len(values)
            summary_row[name+'_mean'] = statistics.mean(values) if values else None
            summary_row[name+'_sample_sd'] = statistics.stdev(values) if len(values)>1 else None
        summaries.append(summary_row)
    write('condition_summary.csv',summaries,['condition','n','complete_five_seeds',
          *[name+suffix for name in metrics for suffix in ('_n','_mean','_sample_sd')]])
    contrasts = []
    for model in MODELS:
        for seed in SEEDS:
            a,b=observed.get((model,seed)),neutral.get((model,seed))
            if a and b:
                contrasts.append(dict(model=model,seed=seed,observed_iou=a['iou'],neutral_iou=b['iou'],
                                      observed_minus_neutral_pp=100*(a['iou']-b['iou'])))
    write('paired_prior_effects.csv',contrasts,
          ['model','seed','observed_iou','neutral_iou','observed_minus_neutral_pp'])
    effects=[]
    axes=('JDR','OAGI','LRBP')
    cells=tuple(itertools.product((0,1),repeat=3))
    for seed in SEEDS:
        if not all((seed,flags) in factorial for flags in cells):
            continue
        for order in (1,2,3):
            for indices in itertools.combinations(range(3),order):
                values=[]
                for flags in cells:
                    sign=1
                    for i in indices:
                        sign *= 2*flags[i]-1
                    values.append(sign*factorial[seed,flags]['iou'])
                effects.append(dict(seed=seed,term=':'.join(axes[i] for i in indices),
                                    factorial_effect_pp=200*statistics.mean(values)))
    write('factorial_effects.csv',effects,['seed','term','factorial_effect_pp'])
    save_json(out/'definitions.json',dict(metric_units='Ratios except fields ending in _pp, which are percentage points.',
        condition_summary='Mean and sample SD of optimizer-seed endpoints; n explicitly reports defined metrics.',
        paired_prior_effects='Same-seed observed minus independently trained neutral IoU; no significance claim.',
        factorial_effect='200 times mean(sign_product * IoU), with enabled=+1 and disabled=-1; standard two-level factorial effects in percentage points. Structural deletions change capacity; these are not capacity-matched causal effects.',
        missing_results='Absent endpoints and undefined metrics remain absent or blank; no simulated values.',
        source='results_index.json and hash-bound endpoint evidence manifests'))


def execute(directory):
    directory = Path(directory).resolve()
    state = read_json(directory / 'status.json')
    verify_snapshot(state)
    lock = (directory / '.suite.lock').open('a')
    device_lock = (Path(state['output_root']) / '.device.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(device_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    child = None
    state.update(status='running', pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat())
    by_key = {t['key']: t for t in state['tasks']}
    env = dict(os.environ, PYTHONUNBUFFERED='1', SAGE_CD_DATA_ROOT=state['data_root'],
               SAGE_CD_OUTPUT_ROOT=state['output_root'], SAGE_CD_TRUST_MANIFEST=state['trust_manifest'])
    env.setdefault('OMP_NUM_THREADS', '8')
    env.setdefault('MKL_NUM_THREADS', '8')

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for task in state['tasks']:
            if task['status'] == 'complete':
                check_result(state, task)
                continue
            if any(by_key[key]['status'] != 'complete' for key in task['dependencies']):
                task.update(status='blocked', error='A required task did not complete')
                save_json(directory / 'status.json', state)
                continue
            task.update(status='running', started_at=datetime.now(timezone.utc).isoformat())
            task.pop('error', None)
            save_json(directory / 'status.json', state)
            print(summary(state), flush=True)
            try:
                if task['kind'] == 'audit':
                    audit(state)
                elif task['kind'] == 'summary':
                    summarize_results(state)
                else:
                    # A previous process may have exited between artifact commit and state update.
                    marker = result_file(state, task)
                    complete_marker = marker and marker.exists()
                    if complete_marker:
                        try:
                            check_result(state, task)
                        except (ValueError, FileNotFoundError, KeyError):
                            complete_marker = False
                    if not complete_marker:
                        command = task_command(state, task)
                        task['command'] = command
                        log_path = directory / 'logs' / (task['key'] + '.log')
                        log_path.parent.mkdir(parents=True, exist_ok=True)
                        task['log'] = str(log_path)
                        with log_path.open('a', encoding='utf-8') as log:
                            child = subprocess.Popen(command, cwd=state['source_snapshot'], env=env,
                                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                     text=True, bufsize=1)
                            state['child_pid'] = child.pid
                            save_json(directory / 'status.json', state)
                            for line in child.stdout:
                                print(line, end='', flush=True)
                                log.write(line); log.flush()
                            code = child.wait()
                        child = None
                        state.pop('child_pid', None)
                        if code:
                            raise RuntimeError(f'Worker exited {code}; see {log_path}')
                    check_result(state, task)
                task.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat())
            except Exception as exc:
                task.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                print('FAILED ' + task['key'] + ': ' + task['error'], flush=True)
            save_json(directory / 'status.json', state)
            print(summary(state), flush=True)
        state['status'] = 'complete' if all(t['status']=='complete' for t in state['tasks']) else 'finished_with_errors'
        save_json(directory / 'status.json', state)
        print(summary(state), flush=True)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        state.update(status='interrupted', error=str(exc))
        state.pop('child_pid', None)
        for task in state['tasks']:
            if task['status'] == 'running':
                task['status'] = 'pending'
        save_json(directory / 'status.json', state)
        raise
    finally:
        device_lock.close(); lock.close()


def launch(directory, state):
    with (directory / 'suite.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen([state['python'], '-u', str(Path(state['source_snapshot']) / 'run_supplementary.py'),
                                  '--execute', str(directory)], cwd=state['source_snapshot'],
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(f'Background PID: {child.pid}\nSuite: {directory}', flush=True)
    print('Follow: python run_supplementary.py --follow ' + str(directory), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing-index', default='local/private_release/docs/experiment_index.json')
    parser.add_argument('--data-root', default=str(DEFAULT_DATA_ROOT))
    parser.add_argument('--output-root', default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument('--trust-manifest', default=str(DEFAULT_TRUST_MANIFEST))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--status', nargs='?', const='latest')
    parser.add_argument('--follow', nargs='?', const='latest')
    parser.add_argument('--execute', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execute:
        return execute(args.execute)
    requested = args.status or args.follow or args.resume
    output_root = Path(args.output_root).expanduser().resolve()
    if requested:
        directory = Path(read_json(output_root / 'supplementary/latest.json')['directory'] if requested=='latest' else requested).resolve()
        state = read_json(directory / 'status.json')
        if args.resume:
            with (directory / '.suite.lock').open('a') as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError('The suite is still running; use --status or --follow') from exc
            verify_snapshot(state)
            for task in state['tasks']:
                if task['status'] in ('failed', 'blocked', 'running') or task['kind'] == 'summary':
                    task['status'] = 'pending'
            save_json(directory / 'status.json', state)
            return launch(directory, state) if args.background else execute(directory)
        print(summary(state), flush=True)
        if args.follow:
            log = directory / 'suite.log'
            offset = max(0, log.stat().st_size - 5000) if log.exists() else 0
            try:
                while True:
                    if log.exists():
                        with log.open(encoding='utf-8', errors='replace') as stream:
                            stream.seek(offset)
                            value = stream.read()
                            offset = stream.tell()
                        print(value, end='', flush=True)
                    state = read_json(directory / 'status.json')
                    if state['status'] in ('complete', 'finished_with_errors', 'interrupted'):
                        print(summary(state), flush=True)
                        break
                    time.sleep(3)
            except KeyboardInterrupt:
                print('\nStopped viewing; the background suite continues.', flush=True)
        return state
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    directory = output_root / 'supplementary' / (stamp + '-paper-v2')
    state = build_plan(read_json(args.existing_index), directory, args.data_root, args.trust_manifest, args.device)
    print(json.dumps(state['counts'], indent=2), flush=True)
    if args.dry_run:
        return state
    directory.mkdir(parents=True, exist_ok=False)
    state['source_snapshot'], state['trust_manifest'] = freeze_source(directory, args.trust_manifest)
    state['trust_manifest_sha256'] = sha256(state['trust_manifest'])
    state.update(output_root=str(output_root), python=sys.executable)
    save_json(directory / 'plan.json', state)
    save_json(directory / 'status.json', state)
    save_json(output_root / 'supplementary/latest.json', {'directory': str(directory)})
    return launch(directory, state) if args.background else execute(directory)


if __name__ == '__main__':
    main()
