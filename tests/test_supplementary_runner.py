"""Campaign planning checks: coverage, independence and resumable evidence."""
import copy
import csv
import importlib.util
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
spec = importlib.util.spec_from_file_location('supplementary_runner', PROJECT / 'run_supplementary.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def frozen_index():
    pairs = [(name, 'observed') for name in runner.MODELS]
    pairs += [('sage_cd', 'neutral'), ('sage_cd', 'shuffled'),
              ('cdmamba', 'neutral'), ('smow_net', 'neutral')]
    pairs += [(name, 'observed') for name in ('sage_cd_delete_jdr', 'sage_cd_delete_oagi', 'sage_cd_delete_lrbp')]
    rows = []
    for model, exposure in pairs:
        for seed in runner.SEEDS:
            condition = model + '/' + exposure
            rows.append(dict(model=model, exposure=exposure, seed=seed, condition=condition,
                             key=condition + '/seed' + str(seed), checkpoint='/unused/' + str(len(rows)),
                             checkpoint_sha256='a' * 64))
    return {'runs': rows}


@pytest.fixture
def plan(tmp_path):
    return runner.build_plan(frozen_index(), tmp_path / 'suite', tmp_path / 'data', tmp_path / 'trust.json')


def test_full_five_seed_training_coverage(plan):
    assert plan['counts'] == dict(existing_endpoints=95, new_training_endpoints=140,
                                 evidence_exports=235, fixed_weight_stress_evaluations=1380,
                                 resource_cases=144, training_profiles=12, tasks=653)
    new = [r for r in plan['endpoints'] if r['origin'] == 'new']
    assert len([r for r in new if r['condition'].startswith('new/neutral/')]) == 45
    assert len([r for r in new if r['condition'].startswith('new/factorial/')]) == 20
    assert len([r for r in new if r['condition'].startswith('new/sensitivity/')]) == 55
    assert len([r for r in new if r['condition'].startswith('new/prior_dropout/')]) == 20
    for row in new:
        cfg = row['config']
        assert cfg['loss'] == {'name': 'bce', 'bce_weight': 1., 'pos_weight': 1.}
        assert cfg['training']['epochs'] == 400
        assert cfg['training']['min_epochs'] == 50
        assert cfg['training']['batch_size'] == 8
        assert cfg['training']['seed'] == row['seed']
        assert cfg['data']['split_dir'] is None


def test_dependencies_precede_tasks_and_all_test_exports_depend_on_selection(plan):
    seen = set()
    assert len({t['key'] for t in plan['tasks']}) == len(plan['tasks'])
    for task in plan['tasks']:
        assert set(task['dependencies']) <= seen
        seen.add(task['key'])
        if task['kind'] == 'evidence' and task['endpoint'].startswith('new/'):
            assert task['dependencies'] == ['validation/' + task['endpoint']]
    stress = [t for t in plan['tasks'] if t['kind']=='stress']
    assert len(stress) == 60
    for row in plan['endpoints']:
        assert row['checkpoint'].endswith('best.pt') if row['origin']=='new' else True
    assert 'generalization' not in str([r.get('config') for r in plan['endpoints'] if r['origin']=='new'])


def test_existing_endpoints_never_become_training_tasks(plan):
    assert all(t['endpoint'].startswith('new/') for t in plan['tasks'] if t['kind']=='train')
    assert len([t for t in plan['tasks'] if t['kind']=='aggregate']) == 47
    assert len([t for t in plan['tasks'] if t['kind']=='mechanism']) == 5
    assert len([t for t in plan['tasks'] if t['kind']=='resources']) == 12
    assert len([t for t in plan['tasks'] if t['kind']=='training_profile']) == 12


def test_index_requires_complete_baselines_and_unique_identities(tmp_path):
    index = frozen_index()
    index['runs'].pop()
    # Removing a deletion breaks its five-seed aggregate even though observed models remain complete.
    with pytest.raises(ValueError, match='five seeds'):
        runner.build_plan(index, tmp_path/'suite', tmp_path/'data', tmp_path/'manifest')
    index = frozen_index()
    index['runs'].append(copy.deepcopy(index['runs'][0]))
    with pytest.raises(ValueError, match='Duplicate'):
        runner.build_plan(index, tmp_path/'suite', tmp_path/'data', tmp_path/'manifest')


def test_completed_train_without_checkpoint_is_not_reused(plan):
    task = next(t for t in plan['tasks'] if t['kind']=='train')
    with pytest.raises(FileNotFoundError, match='completion marker'):
        runner.check_result(plan, task)


def test_train_resume_uses_last_and_keeps_the_recorded_recipe(plan, tmp_path):
    plan['source_snapshot'] = str(PROJECT)
    plan['python'] = sys.executable
    task = next(t for t in plan['tasks'] if t['kind']=='train')
    row = next(r for r in plan['endpoints'] if r['key']==task['endpoint'])
    run = Path(row['config']['output_dir'])
    run.mkdir(parents=True)
    (run/'last.pt').write_bytes(b'test-only')
    command = runner.task_command(plan, task)
    assert command[-2:] == ['--resume', str(run/'last.pt')]
    assert runner.read_json(run/'run_config.json') == row['config']


def test_completed_marker_requires_selected_checkpoint_hash(plan, tmp_path):
    task = next(t for t in plan['tasks'] if t['kind']=='evidence' and t['endpoint'].startswith('existing/'))
    marker = runner.result_file(plan, task)
    runner.save_json(marker, {'status': 'complete', 'checkpoint_sha256': 'b'*64})
    with pytest.raises(ValueError, match='selected checkpoint'):
        runner.check_result(plan, task)


def test_failed_worker_blocks_dependencies_but_keeps_independent_work(tmp_path, monkeypatch):
    checkpoint=tmp_path/'original.pt'
    checkpoint.write_bytes(b'fixture weights')
    checksum=runner.sha256(checkpoint)
    state = dict(directory=str(tmp_path), output_root=str(tmp_path), source_snapshot=str(tmp_path),
                 data_root=str(tmp_path), trust_manifest=str(tmp_path/'trust'), python=sys.executable,
                 status='prepared', counts={}, pending_inputs=[], endpoints=[
                     dict(key='new/train', origin='new', checkpoint=str(tmp_path/'run/best.pt'), config={'output_dir': str(tmp_path/'run'),
                          'training': {'epochs': 400}}, evidence_directory=str(tmp_path/'no-evidence')),
                     dict(key='existing/model', origin='existing', checkpoint=str(checkpoint), checkpoint_sha256=checksum,
                          evidence_directory=str(tmp_path/'also-no-evidence'))],
                 tasks=[dict(key='bad',kind='train',endpoint='new/train',status='pending',dependencies=[]),
                        dict(key='dependent',kind='evidence',endpoint='new/train',status='pending',dependencies=['bad']),
                        dict(key='independent',kind='mechanism',endpoint='existing/model',status='pending',dependencies=[]),
                        dict(key='summary',kind='summary',status='pending',dependencies=[])])
    runner.save_json(tmp_path/'status.json',state)
    monkeypatch.setattr(runner,'verify_snapshot',lambda value: None)
    def command(value,task):
        if task['key']=='bad':
            return [sys.executable,'-c','import sys;sys.exit(3)']
        marker=runner.result_file(value,task)
        script=("import json;from pathlib import Path;"
                f"p=Path({str(marker)!r});p.parent.mkdir(parents=True,exist_ok=True);"
                "p.write_text(json.dumps({'status':'complete','checkpoint_sha256':'"+checksum+"'}))")
        return [sys.executable,'-c',script]
    monkeypatch.setattr(runner,'task_command',command)
    runner.execute(tmp_path)
    result=runner.read_json(tmp_path/'status.json')
    assert result['status']=='finished_with_errors'
    assert [t['status'] for t in result['tasks']]==['failed','blocked','complete','complete']
    assert runner.read_json(tmp_path/'results_index.json')['status']=='partial'


def test_factorial_table_uses_all_eight_cells_and_percentage_point_effects(plan):
    rows=[]
    for row in plan['endpoints']:
        flags=None
        if row['origin']=='existing' and row['model']=='sage_cd' and row['exposure']=='observed':
            flags=(1,1,1)
        elif row['origin']=='existing' and row['model'].startswith('sage_cd_delete_'):
            flags=tuple(int(row['model']!='sage_cd_delete_'+k) for k in ('jdr','oagi','lrbp'))
        elif row['condition'].startswith('new/factorial/'):
            flags=tuple(map(int,row['condition'].rsplit('/',1)[-1]))
        if flags is not None:
            j,o,l=(2*x-1 for x in flags)
            score=.5+.01*j+.02*o+.03*l+.04*j*l
            rows.append(dict(row,metrics={'unique_pixel':{'iou':score}}))
    runner.write_summary_tables(plan,rows)
    with (Path(plan['directory'])/'tables/factorial_effects.csv').open() as stream:
        effects=list(csv.DictReader(stream))
    assert len(effects)==35
    expected={'JDR':2.,'OAGI':4.,'LRBP':6.,'JDR:OAGI':0.,'JDR:LRBP':8.,'OAGI:LRBP':0.,'JDR:OAGI:LRBP':0.}
    assert all(float(r['factorial_effect_pp'])==pytest.approx(expected[r['term']]) for r in effects)
