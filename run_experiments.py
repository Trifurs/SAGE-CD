"""Run five-seed controlled experiments, with persistent total progress."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4
from utils import load_config, save_json, config_hash
from utils.config import experiment_config_paths
from utils.paths import PROJECT_ROOT, DEFAULT_OUTPUT_ROOT

SEEDS = (42, 123, 2026, 3407, 777)


def entries(group):
    configs = PROJECT_ROOT / 'configs'
    paths = []
    if group in ('all', 'main'):
        paths.append(('main', 'sage_cd', configs / 'default.json'))
    for category, directory in [('comparison','compare'), ('ablation','ablation'), ('prior','prior')]:
        if group in ('all', category):
            paths.extend((category, name, path) for name, path in experiment_config_paths(configs, directory))
    result = []
    baseline = load_config(configs / 'default.json')
    for category, variant, path in paths:
        config = load_config(path)
        for key in ('data', 'loss', 'training'):
            actual, expected = dict(config[key]), dict(baseline[key])
            if category == 'prior' and key == 'data':
                actual.pop('susceptibility_exposure'); expected.pop('susceptibility_exposure')
            if actual != expected:
                raise ValueError(f'Uncontrolled {key} difference: {path}')
        for seed in SEEDS:
            cfg = json.loads(json.dumps(config))
            cfg['training']['seed'] = seed
            exposure = cfg['data']['susceptibility_exposure']
            name = variant if category == 'ablation' else cfg['model']['name']
            key = f"{category}/{name}/{exposure}/seed{seed}"
            result.append(dict(key=key, config=cfg, status='pending', source_config=str(path.relative_to(PROJECT_ROOT))))
    return result


@contextmanager
def lock_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process already owns '+str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_state(directory):
    directory = Path(directory).expanduser().resolve()
    if directory.is_file():
        directory = directory.parent
    return directory, json.loads((directory/'status.json').read_text())


def summary(state):
    rows = state['runs']
    done = sum(r['status']=='complete' for r in rows)
    failed = sum(r['status']=='failed' for r in rows)
    active = next((r['key'] for r in rows if r['status']=='running'), '-')
    msg = f"TOTAL {done}/{len(rows)} ({100*done/max(1,len(rows)):.1f}%) | failed={failed} | suite={state['status']} | active={active}"
    active_row = next((r for r in rows if r['status']=='running'), None)
    if active_row:
        metadata = Path(active_row['directory'])/'run.json'
        if metadata.exists():
            try:
                run = json.loads(metadata.read_text())
                epoch = run.get('last_epoch',0)
                msg += f" | epoch={epoch}/{active_row['config']['training']['epochs']} | val_best={run.get('best_val_unique_iou')}"
            except (OSError, ValueError):
                pass
    return msg


def execute(directory):
    directory, state = read_state(directory)
    log = directory/'suite.log'
    def say(value):
        print(value, flush=True)
        with log.open('a',encoding='utf-8') as stream:
            stream.write(value+'\n')
    with lock_file(directory/'.suite.lock'), lock_file(DEFAULT_OUTPUT_ROOT/'.device.lock'):
        from utils.engine import source_identity
        state.update(status='running',pid=os.getpid())
        state.pop('error',None)
        save_json(directory/'status.json', state)
        child = None
        try:
            if state['source_identity'] != source_identity():
                raise ValueError('Frozen implementation changed; start a new suite')
            for row in state['runs']:
                if row['status']=='complete':
                    if not (Path(row['directory'])/'best.pt').is_file():
                        raise FileNotFoundError('Completed run has lost best.pt: '+row['key'])
                    completed_splits = ['val','test'] if state['evaluate_test'] else ['val']
                    if all(Path(row.get('evaluations',{}).get(split,'/missing')).is_file() for split in completed_splits):
                        from utils.raster_inference import file_sha256
                        checksum = file_sha256(Path(row['directory'])/'best.pt')
                        for split in completed_splits:
                            report = json.loads(Path(row['evaluations'][split]).read_text())
                            if (report.get('complete') is not True or report.get('split') != split
                                    or report.get('checkpoint_sha256') != checksum):
                                raise ValueError('Completed evaluation no longer matches its selected weights: '+row['key'])
                        continue
                    row['status'] = 'pending'
                run_dir = Path(row['directory'])
                run_dir.mkdir(parents=True, exist_ok=True)
                config = row['config']
                metadata_file = run_dir/'run.json'
                trained = (metadata_file.exists() and json.loads(metadata_file.read_text()).get('status')=='complete')
                row['status'] = 'running'
                state['status'] = 'running'
                save_json(directory/'status.json', state)
                say(summary(state))
                if not trained:
                    prepared = run_dir/'run_config.json'
                    save_json(prepared,config)
                    command = [sys.executable,'-u',str(PROJECT_ROOT/'train.py'),'--config',str(prepared)]
                    if (run_dir/'last.pt').exists():
                        command += ['--resume',str(run_dir/'last.pt')]
                    elif any(p.name not in ('run_config.json','.run.lock') for p in run_dir.iterdir()):
                        # A crash before epoch one has no optimizer state to resume.
                        # Keep its evidence and reserve a new attempt directory.
                        attempts = row.setdefault('previous_attempts',[])
                        attempts.append(str(run_dir))
                        run_dir = Path(row['base_directory'])/f'attempt-{len(attempts)+1}'
                        run_dir.mkdir(parents=True,exist_ok=False)
                        row['directory'] = str(run_dir)
                        config['output_dir'] = str(run_dir)
                        prepared = run_dir/'run_config.json'
                        save_json(prepared,config)
                        command = [sys.executable,'-u',str(PROJECT_ROOT/'train.py'),'--config',str(prepared)]
                    save_json(directory/'status.json', state)
                    say('RUN '+row['key'])
                    with log.open('a',encoding='utf-8') as suite_log:
                        child = subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                                 text=True,bufsize=1)
                        state['child_pid'] = child.pid
                        save_json(directory/'status.json',state)
                        for line in child.stdout:
                            print(line,end='',flush=True)
                            suite_log.write(line);suite_log.flush()
                        code = child.wait()
                    child = None
                    if code:
                        raise RuntimeError(f"Training exited {code}: {row['key']}")
                splits = ['val'] + (['test'] if state['evaluate_test'] else [])
                row['evaluations'] = row.get('evaluations',{})
                for split in splits:
                    out = run_dir/f'evaluation_{split}.json'
                    if out.exists():
                        report = json.loads(out.read_text())
                        if not report.get('complete'):
                            raise ValueError('Existing evaluation is incomplete: '+str(out))
                    else:
                        command = [sys.executable,'-u',str(PROJECT_ROOT/'evaluate.py'), '--checkpoint',str(run_dir/'best.pt'),
                                   '--split',split,'--output',str(out)]
                        with log.open('a',encoding='utf-8') as suite_log:
                            child = subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                            state['child_pid'] = child.pid
                            save_json(directory/'status.json',state)
                            for line in child.stdout:
                                print(line,end='',flush=True);suite_log.write(line);suite_log.flush()
                            code = child.wait()
                        child = None
                        if code: raise RuntimeError(f'Evaluation exited {code}: {split}')
                    if not out.is_file():
                        raise FileNotFoundError('Evaluation returned without its result: '+str(out))
                    report = json.loads(out.read_text())
                    from utils.raster_inference import file_sha256
                    if (report.get('complete') is not True or report.get('split') != split
                            or report.get('checkpoint_sha256') != file_sha256(run_dir/'best.pt')):
                        raise ValueError('Evaluation completeness/selected checkpoint mismatch: '+str(out))
                    row['evaluations'][split] = str(out)
                row['status'] = 'complete'
                state.pop('child_pid',None)
                save_json(directory/'status.json',state)
                say(summary(state))
            state['status'] = 'complete'
            save_json(directory/'status.json',state)
            say(summary(state))
        except BaseException as exc:
            if child is not None and child.poll() is None:
                child.terminate()
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill();child.wait()
            state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc))
            for row in state['runs']:
                if row['status']=='running': row['status']='failed'
            save_json(directory/'status.json',state)
            say(summary(state))
            raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',nargs='?',choices=['all','main','comparison','ablation','prior'],default='all')
    p.add_argument('--background',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--evaluate-test',action='store_true',help='Explicitly assess fixed selected weights on test after training')
    p.add_argument('--resume',metavar='SUITE')
    p.add_argument('--status',nargs='?',const='latest',metavar='SUITE')
    p.add_argument('--follow',nargs='?',const='latest',metavar='SUITE')
    p.add_argument('--execute',help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.execute:
        return execute(a.execute)
    requested = a.status or a.follow
    if requested:
        if requested=='latest':
            requested = json.loads((DEFAULT_OUTPUT_ROOT/'latest_suite.json').read_text())['directory']
        directory,state = read_state(requested)
        print(summary(state),flush=True)
        if not a.follow: return state
        offset = max(0,(directory/'suite.log').stat().st_size-12000) if (directory/'suite.log').exists() else 0
        try:
            while True:
                log = directory/'suite.log'
                if log.exists():
                    with log.open('r',encoding='utf-8',errors='replace') as f:
                        f.seek(offset)
                        value = f.read();offset=f.tell()
                        if value: print(value,end='',flush=True)
                _,state = read_state(directory)
                print(summary(state),flush=True)
                if state['status'] in ('complete','failed','interrupted'): break
                time.sleep(5)
        except KeyboardInterrupt:
            print('Stopped viewing; background experiment is unchanged.')
        return state
    if a.resume:
        directory,state = read_state(a.resume)
        if a.dry_run:
            print(summary(state),flush=True)
            for row in state['runs']: print(row['key'],row['status'])
            return state
    else:
        runs = entries(a.group)
        print(f'{len(runs)} runs; 5 seeds {list(SEEDS)}; group={a.group}',flush=True)
        if a.dry_run:
            for row in runs: print(row['key'])
            return runs
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'-'+uuid4().hex[:8]
        directory = DEFAULT_OUTPUT_ROOT/'suites'/stamp
        directory.mkdir(parents=True,exist_ok=False)
        for row in runs:
            location = directory/'runs'/row['key']
            row['directory']=row['base_directory']=str(location)
            row['config']['output_dir'] = str(location)
        from utils.engine import source_identity
        state=dict(schema_version=1,model='SAGE-CD',group=a.group,status='prepared',evaluate_test=a.evaluate_test,
                   source_identity=source_identity(),seeds=list(SEEDS),runs=runs)
        save_json(directory/'status.json',state)
        save_json(DEFAULT_OUTPUT_ROOT/'latest_suite.json',dict(directory=str(directory)))
    print('Suite: '+str(directory),flush=True)
    if a.background:
        with (directory/'launcher.log').open('a',encoding='utf-8') as out:
            proc = subprocess.Popen([sys.executable,'-u',str(PROJECT_ROOT/'run_experiments.py'),'--execute',str(directory)],
                                    cwd=PROJECT_ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'Background PID={proc.pid}\nView total progress: {sys.executable} {PROJECT_ROOT / "run_experiments.py"} --follow {directory}',flush=True)
        return dict(directory=str(directory),pid=proc.pid)
    return execute(directory)

if __name__=='__main__':
    main()
