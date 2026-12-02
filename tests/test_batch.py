"""Batch matrix, progress and crash/resume tests without starting training."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import types

import pytest

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT))
SPEC = importlib.util.spec_from_file_location('sage_cd_batch_tests_runner', RELEASE_ROOT / 'run_experiments.py')
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


def read_json(path):
    return json.loads(Path(path).read_text())


@pytest.fixture
def isolated_runtime(tmp_path, monkeypatch):
    output = tmp_path / 'results'
    monkeypatch.setattr(batch, 'DEFAULT_OUTPUT_ROOT', output)
    monkeypatch.setitem(sys.modules, 'utils.engine', types.SimpleNamespace(source_identity=lambda: {'frozen': 'test-source'}))
    return output


@pytest.mark.parametrize('group,count,subjects', [
    ('main', 5, 1), ('comparison', 55, 11), ('ablation', 15, 3), ('prior', 20, 4), ('all', 95, 19),
])
def test_final_matrix_five_seeds_unique_keys_and_controlled_protocol(group, count, subjects):
    rows = batch.entries(group)
    baseline = batch.load_config(RELEASE_ROOT / 'configs/default.json')
    assert len(rows) == count
    assert len({row['key'] for row in rows}) == count
    assert baseline['data']['require_disjoint_patches'] is True
    conditions = {}
    for row in rows:
        config = row['config']
        category, name, exposure, seed_name = row['key'].split('/')
        if category == 'ablation':
            deleted = name.removeprefix('sage_cd_delete_')
            assert config['model']['name'] == 'sage_cd'
            assert config['model']['study_options'][f'enable_{deleted}'] is False
        else:
            assert config['model']['name'] == name
        assert config['model']['in_channels'] == 13
        assert exposure == config['data']['susceptibility_exposure']
        assert seed_name == 'seed' + str(config['training']['seed'])
        assert row['status'] == 'pending'
        assert not Path(row['source_config']).is_absolute()
        conditions.setdefault((category, name, exposure), []).append(config['training']['seed'])
        assert config['loss'] == baseline['loss']
        training = dict(config['training'])
        training['seed'] = baseline['training']['seed']
        assert training == baseline['training']
        data = dict(config['data'])
        data['susceptibility_exposure'] = baseline['data']['susceptibility_exposure']
        assert data == baseline['data']
        if category != 'prior':
            assert exposure == 'observed'
    assert len(conditions) == subjects
    assert all(seeds == [42, 123, 2026, 3407, 777] for seeds in conditions.values())
    if group in ('prior', 'all'):
        actual_prior = {(name, exposure) for category, name, exposure in conditions if category == 'prior'}
        assert actual_prior == {('sage_cd', 'neutral'), ('sage_cd', 'shuffled'),
                                ('cdmamba', 'neutral'), ('smow_net', 'neutral')}


def test_entries_return_independent_configs_across_seeds():
    rows = batch.entries('main')
    rows[0]['config']['training']['seed'] = -1
    rows[0]['config']['data']['normalization'] = 'changed'
    assert rows[1]['config']['training']['seed'] == 123
    assert rows[1]['config']['data']['normalization'] != 'changed'
    assert batch.entries('main')[0]['config']['training']['seed'] == 42


def test_catalog_and_original_config_references_resolve_the_same_variant():
    configs = RELEASE_ROOT / 'configs'
    catalog = read_json(configs / 'experiments.json')
    for group, variants in catalog['variants'].items():
        for name in variants:
            selected = batch.load_config(f'{configs}/experiments.json#{group}/{name}')
            assert selected == batch.load_config(configs / group / f'{name}.json')


@pytest.mark.parametrize('block', ['data', 'loss', 'training'])
@pytest.mark.parametrize('group,folder', [('comparison', 'compare'), ('prior', 'prior')])
def test_uncontrolled_config_changes_are_rejected(tmp_path, monkeypatch, block, group, folder):
    project = tmp_path / 'project'
    shutil.copytree(RELEASE_ROOT / 'configs', project / 'configs')
    target = project / 'configs' / 'experiments.json'
    config = read_json(target)
    variant = next(iter(config['variants'][folder].values()))
    variant.setdefault(block, {})['unexpected_protocol_difference'] = True
    target.write_text(json.dumps(config))
    monkeypatch.setattr(batch, 'PROJECT_ROOT', project)
    with pytest.raises(ValueError, match='Uncontrolled ' + block):
        batch.entries(group)


@pytest.mark.parametrize('group,count', [('main', 5), ('comparison', 55), ('ablation', 15), ('prior', 20), ('all', 95)])
def test_dry_run_prints_plan_and_never_writes_or_executes(isolated_runtime, monkeypatch, capsys, group, count):
    def forbidden(*args, **kwargs):
        raise AssertionError('dry-run attempted a mutation or subprocess')
    monkeypatch.setattr(batch, 'save_json', forbidden)
    monkeypatch.setattr(batch, 'execute', forbidden)
    monkeypatch.setattr(batch.subprocess, 'Popen', forbidden)
    rows = batch.main([group, '--dry-run'])
    assert len(rows) == count
    assert not isolated_runtime.exists()
    output = capsys.readouterr().out
    assert f'{count} runs;' in output
    assert '5 seeds [42, 123, 2026, 3407, 777]' in output
    assert rows[0]['key'] in output


def make_suite(tmp_path, evaluate_test=False, row_status='pending'):
    directory = tmp_path / 'suite'
    run = directory / 'runs' / 'main' / 'sage_cd' / 'observed' / 'seed42'
    row = copy.deepcopy(batch.entries('main')[0])
    row.update(directory=str(run), base_directory=str(run), status=row_status)
    row['config']['output_dir'] = str(run)
    state = dict(schema_version=1, model='SAGE-CD', group='main', status='prepared',
                 evaluate_test=evaluate_test, source_identity={'frozen': 'test-source'},
                 seeds=list(batch.SEEDS), runs=[row])
    batch.save_json(directory / 'status.json', state)
    return directory, run


def fake_processes(monkeypatch, action):
    calls = []
    class Child:
        def __init__(self, command, **kwargs):
            self.command = list(command)
            self.pid = 10000 + len(calls)
            self.stdout = io.StringIO('mock live progress\n')
            self.terminated = False
            self.code = action(self.command)
            calls.append(self.command)
        def wait(self, timeout=None):
            return self.code
        def poll(self):
            return self.code
        def terminate(self):
            self.terminated = True
        def kill(self):
            self.terminated = True
    monkeypatch.setattr(batch.subprocess, 'Popen', Child)
    return calls


def record_success(command):
    script = Path(command[2]).name
    if script == 'train.py':
        config = read_json(command[command.index('--config') + 1])
        directory = Path(config['output_dir'])
        batch.save_json(directory / 'run.json', {'status': 'complete', 'last_epoch': 5, 'best_val_unique_iou': .77})
        (directory / 'best.pt').write_bytes(b'fixed-weights')
        (directory / 'last.pt').write_bytes(b'last-weights')
    elif script == 'evaluate.py':
        checkpoint = Path(command[command.index('--checkpoint') + 1])
        split = command[command.index('--split') + 1]
        config = read_json(checkpoint.parent / 'run_config.json') if (checkpoint.parent / 'run_config.json').exists() else batch.entries('main')[0]['config']
        batch.save_json(command[command.index('--output') + 1],
                        dict(complete=True, split=split, threshold=.5, checkpoint=str(checkpoint.resolve()),
                             checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                             selected_epoch=5, model=config['model'], seed=config['training']['seed'], config=config,
                             metrics=dict(complete=True, evaluated_samples=1, total_samples=1)))
    else:
        raise AssertionError('unexpected executable: ' + script)
    return 0


def test_summary_has_total_completion_failures_active_and_live_epoch(tmp_path):
    directory = tmp_path / 'running'
    batch.save_json(directory / 'run.json', dict(last_epoch=17, best_val_unique_iou=.772))
    rows = [dict(key='done1', status='complete'), dict(key='done2', status='complete'),
            dict(key='bad', status='failed'), dict(key='active', status='running', directory=str(directory),
                                                  config=dict(training=dict(epochs=400)))]
    result = batch.summary(dict(status='running', runs=rows))
    assert 'TOTAL 2/4 (50.0%)' in result
    assert 'failed=1' in result and 'active=active' in result
    assert 'epoch=17/400' in result and 'val_best=0.772' in result


@pytest.mark.parametrize('argument', ['--status', '--follow'])
def test_status_and_follow_show_total_without_running_or_writing(tmp_path, isolated_runtime, monkeypatch, capsys, argument):
    directory, run = make_suite(tmp_path, row_status='complete')
    state = read_json(directory / 'status.json')
    state['status'] = 'complete'
    batch.save_json(directory / 'status.json', state)
    batch.save_json(isolated_runtime / 'latest_suite.json', dict(directory=str(directory)))
    (directory / 'suite.log').write_text('completed scientific evaluation\n')
    before = (directory / 'status.json').read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError('status/follow attempted mutation or execution')
    monkeypatch.setattr(batch, 'save_json', forbidden)
    monkeypatch.setattr(batch.subprocess, 'Popen', forbidden)
    result = batch.main([argument])
    assert result['status'] == 'complete'
    assert (directory / 'status.json').read_bytes() == before
    assert 'TOTAL 1/1 (100.0%)' in capsys.readouterr().out


def test_execute_training_val_and_explicit_test_then_resume_no_repeat(tmp_path, isolated_runtime, monkeypatch, capsys):
    directory, run = make_suite(tmp_path, evaluate_test=True)
    calls = fake_processes(monkeypatch, record_success)
    batch.execute(directory)
    assert [Path(command[2]).name for command in calls] == ['train.py', 'evaluate.py', 'evaluate.py']
    assert [command[command.index('--split') + 1] for command in calls[1:]] == ['val', 'test']
    state = read_json(directory / 'status.json')
    assert state['status'] == state['runs'][0]['status'] == 'complete'
    assert set(state['runs'][0]['evaluations']) == {'val', 'test'}
    assert 'TOTAL 1/1 (100.0%)' in capsys.readouterr().out
    batch.main(['--resume', str(directory)])
    assert len(calls) == 3


def test_default_suite_evaluates_validation_only(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path)
    calls = fake_processes(monkeypatch, record_success)
    batch.execute(directory)
    assert len(calls) == 2
    assert calls[-1][calls[-1].index('--split') + 1] == 'val'
    assert not (run / 'evaluation_test.json').exists()


def test_training_crash_resumes_last_checkpoint_and_clears_stale_error(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path)
    def fail_training(command):
        config = read_json(command[command.index('--config') + 1])
        location = Path(config['output_dir'])
        batch.save_json(location / 'run.json', dict(status='running', last_epoch=3))
        (location / 'last.pt').write_bytes(b'optimizer-resume-state')
        return 7
    first_calls = fake_processes(monkeypatch, fail_training)
    with pytest.raises(RuntimeError, match='Training exited 7'):
        batch.execute(directory)
    assert read_json(directory / 'status.json')['status'] == 'failed'
    assert len(first_calls) == 1
    calls = fake_processes(monkeypatch, record_success)
    batch.main(['--resume', str(directory)])
    assert Path(calls[0][2]).name == 'train.py'
    assert calls[0][calls[0].index('--resume') + 1] == str(run / 'last.pt')
    state = read_json(directory / 'status.json')
    assert state['status'] == 'complete'
    assert not state.get('error')


def test_evaluation_failure_resume_does_not_retrain_complete_model_or_repeat_val(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path, evaluate_test=True)
    def fail_test(command):
        if Path(command[2]).name == 'evaluate.py' and command[command.index('--split') + 1] == 'test':
            return 9
        return record_success(command)
    calls = fake_processes(monkeypatch, fail_test)
    with pytest.raises(RuntimeError, match='Evaluation exited 9'):
        batch.execute(directory)
    assert len(calls) == 3 and (run / 'evaluation_val.json').is_file()
    assert read_json(run / 'run.json')['status'] == 'complete'
    resumed_calls = fake_processes(monkeypatch, record_success)
    batch.main(['--resume', str(directory)])
    assert len(resumed_calls) == 1
    assert Path(resumed_calls[0][2]).name == 'evaluate.py'
    assert resumed_calls[0][resumed_calls[0].index('--split') + 1] == 'test'
    assert read_json(directory / 'status.json')['status'] == 'complete'


def test_crash_before_epoch_one_preserves_attempt_and_starts_fresh_directory(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path)
    run.mkdir(parents=True)
    batch.save_json(run / 'run.json', {'status': 'running', 'last_epoch': 0})
    evidence = (run / 'run.json').read_bytes()
    calls = fake_processes(monkeypatch, record_success)
    batch.execute(directory)
    state = read_json(directory / 'status.json')
    row = state['runs'][0]
    assert row['previous_attempts'] == [str(run)]
    assert Path(row['directory']) == run / 'attempt-2'
    assert row['config']['output_dir'] == row['directory']
    assert (run / 'run.json').read_bytes() == evidence
    assert '--resume' not in calls[0]


@pytest.mark.parametrize('report', [None, {'complete': False}])
def test_zero_exit_evaluation_without_complete_report_cannot_complete_suite(tmp_path, isolated_runtime, monkeypatch, report):
    directory, run = make_suite(tmp_path)
    def malformed_evaluation(command):
        if Path(command[2]).name == 'train.py':
            return record_success(command)
        if report is not None:
            batch.save_json(command[command.index('--output') + 1], report)
        return 0
    fake_processes(monkeypatch, malformed_evaluation)
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        batch.execute(directory)
    state = read_json(directory / 'status.json')
    assert state['status'] == 'failed'
    assert state['runs'][0]['status'] != 'complete'


def test_dry_run_with_resume_never_writes_or_executes(tmp_path, isolated_runtime, monkeypatch, capsys):
    directory, run = make_suite(tmp_path)
    before = (directory / 'status.json').read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError('dry-run resume attempted mutation or execution')
    monkeypatch.setattr(batch, 'save_json', forbidden)
    monkeypatch.setattr(batch, 'execute', forbidden)
    monkeypatch.setattr(batch.subprocess, 'Popen', forbidden)
    result = batch.main(['--resume', str(directory), '--dry-run'])
    assert result is not None
    assert (directory / 'status.json').read_bytes() == before
    assert not run.exists()
    assert not isolated_runtime.exists()
    assert 'seed42' in capsys.readouterr().out


def test_source_change_refuses_training(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path)
    state = read_json(directory / 'status.json')
    state['source_identity'] = {'different': 'source'}
    batch.save_json(directory / 'status.json', state)
    def forbidden(*args, **kwargs):
        raise AssertionError('changed source must not start subprocesses')
    monkeypatch.setattr(batch.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError, match='Frozen implementation changed'):
        batch.execute(directory)
    assert not run.exists()


def test_completed_run_with_missing_weights_fails_without_retraining(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path, row_status='complete')
    def forbidden(*args, **kwargs):
        raise AssertionError('completed run must not be silently retrained')
    monkeypatch.setattr(batch.subprocess, 'Popen', forbidden)
    with pytest.raises(FileNotFoundError, match='lost best.pt'):
        batch.execute(directory)
    assert read_json(directory / 'status.json')['status'] == 'failed'


def test_completed_run_missing_evaluation_repairs_only_missing_result(tmp_path, isolated_runtime, monkeypatch):
    directory, run = make_suite(tmp_path, evaluate_test=True)
    fake_processes(monkeypatch, record_success)
    batch.execute(directory)
    (run / 'evaluation_test.json').unlink()
    calls = fake_processes(monkeypatch, record_success)
    batch.main(['--resume', str(directory)])
    assert len(calls) == 1
    assert Path(calls[0][2]).name == 'evaluate.py'
    assert calls[0][calls[0].index('--split') + 1] == 'test'
    state = read_json(directory / 'status.json')
    assert state['status'] == state['runs'][0]['status'] == 'complete'
    assert (run / 'evaluation_test.json').is_file()


@pytest.mark.parametrize('change', ['incomplete', 'wrong_split', 'wrong_checkpoint', 'malformed_json'])
def test_completed_results_are_revalidated_before_resume_skips_them(tmp_path, isolated_runtime, monkeypatch, change):
    directory, run = make_suite(tmp_path)
    fake_processes(monkeypatch, record_success)
    batch.execute(directory)
    result = run / 'evaluation_val.json'
    report = read_json(result)
    if change == 'incomplete':
        report['complete'] = False
    elif change == 'wrong_split':
        report['split'] = 'test'
    elif change == 'wrong_checkpoint':
        report['checkpoint_sha256'] = '0' * 64
    if change == 'malformed_json':
        result.write_text('{truncated')
    else:
        batch.save_json(result, report)
    def forbidden(*args, **kwargs):
        raise AssertionError('invalid completed evidence must not silently cause retraining')
    monkeypatch.setattr(batch.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError):
        batch.main(['--resume', str(directory)])
    assert read_json(directory / 'status.json')['status'] == 'failed'
