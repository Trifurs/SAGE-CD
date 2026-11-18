"""Portable path defaults must not change explicit experiments or trust rules."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from utils import config as config_module
from utils import engine, paths


def test_public_checkout_defaults_require_no_local_files_or_weights(tmp_path):
    resolved = paths.resolve_runtime_paths(tmp_path, {})
    assert resolved == {
        'data_root': tmp_path / 'data/dataset',
        'output_root': tmp_path / 'outputs',
        'checkpoint': tmp_path / 'weights/seed42.pt',
        'trust_manifest': tmp_path / 'weights/manifest.json',
    }
    assert not (tmp_path / 'local').exists()
    assert not (tmp_path / 'weights').exists()


def test_private_path_defaults_and_environment_precedence_are_project_relative(tmp_path):
    (tmp_path / 'local').mkdir()
    (tmp_path / 'local/runtime_paths.json').write_text(json.dumps({
        'data_root': 'private-data', 'output_root': 'private-runs',
        'checkpoint': 'private-weights/best.pt', 'trust_manifest': 'private-weights/trusted.json',
    }))
    private = paths.resolve_runtime_paths(tmp_path, {})
    assert private['data_root'] == tmp_path / 'private-data'
    selected = paths.resolve_runtime_paths(tmp_path, {
        'SAGE_CD_DATA_ROOT': 'env-data', 'SAGE_CD_OUTPUT_ROOT': str(tmp_path / 'env-runs'),
        'SAGE_CD_CHECKPOINT': 'env-weights/best.pt', 'SAGE_CD_TRUST_MANIFEST': 'env-weights/trusted.json',
    })
    assert selected == {'data_root': tmp_path / 'env-data', 'output_root': tmp_path / 'env-runs',
                        'checkpoint': tmp_path / 'env-weights/best.pt',
                        'trust_manifest': tmp_path / 'env-weights/trusted.json'}


@pytest.mark.parametrize('private', [{'training': {'lr': 1}}, {'data_root': False}, []])
def test_private_paths_cannot_override_mathematics_or_accept_invalid_paths(tmp_path, private):
    (tmp_path / 'local').mkdir()
    (tmp_path / 'local/runtime_paths.json').write_text(json.dumps(private))
    with pytest.raises(ValueError, match='paths|path'):
        paths.resolve_runtime_paths(tmp_path, {})


def test_default_inheritance_consumes_private_defaults_but_explicit_configs_win(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(config_module, 'DEFAULT_DATA_ROOT', tmp_path / 'private-data')
    monkeypatch.setattr(config_module, 'DEFAULT_OUTPUT_ROOT', tmp_path / 'private-runs')
    base = tmp_path / 'default.json'
    base.write_text(json.dumps({'data': {'root': 'data/dataset', 'split_dir': None},
         'output_root': 'outputs', 'output_dir': 'runs/example'}))
    child = tmp_path / 'child.json'
    child.write_text(json.dumps({'extends': 'default.json'}))
    selected = config_module.load_config(child)
    assert selected['data']['root'] == str(tmp_path / 'private-data')
    assert selected['output_dir'] == str(tmp_path / 'private-runs/runs/example')
    child.write_text(json.dumps({'extends': 'default.json',
        'data': {'root': 'explicit-data', 'split_dir': 'explicit-splits'}, 'output_root': 'explicit-runs'}))
    selected = config_module.load_config(child)
    assert selected['data']['root'] == str(tmp_path / 'explicit-data')
    assert selected['data']['split_dir'] == str(tmp_path / 'explicit-splits')
    assert selected['output_dir'] == str(tmp_path / 'explicit-runs/runs/example')


def _recorded_config(root, split_dir=None):
    return {'config': {'data': {'root': str(root), 'split_dir': split_dir,
                       'normalization': 'per_patch_minmax', 'susceptibility_exposure': 'observed'},
                       'training': {'seed': 777}, 'model': {'name': 'sage_cd', 'in_channels': 13},
                       'output_root': '/recorded-output'}}


def test_inference_can_relocate_missing_data_without_mutating_checkpoint(tmp_path, monkeypatch):
    old = tmp_path / 'missing-location'
    target = tmp_path / 'relocated'
    monkeypatch.setattr(paths, 'DEFAULT_DATA_ROOT', target)
    state = _recorded_config(old, str(old / 'splits/custom'))
    saved = copy.deepcopy(state)
    runtime = engine.inference_config(state)
    assert runtime['data']['root'] == str(target)
    assert runtime['data']['split_dir'] == str(target / 'splits/custom')
    assert runtime['data']['normalization'] == 'per_patch_minmax'
    assert runtime['training']['seed'] == 777
    assert state == saved


def test_accessible_recorded_data_and_explicit_inference_config_take_precedence(tmp_path, monkeypatch):
    old = tmp_path / 'recorded'; old.mkdir()
    monkeypatch.setattr(paths, 'DEFAULT_DATA_ROOT', tmp_path / 'unrelated-default')
    state = _recorded_config(old)
    assert engine.inference_config(state)['data']['root'] == str(old)
    explicit = tmp_path / 'explicit.json'
    payload = copy.deepcopy(state['config'])
    payload['data']['root'] = str(tmp_path / 'requested-data')
    payload['output_root'] = str(tmp_path / 'requested-runs')
    explicit.write_text(json.dumps(payload))
    runtime = engine.inference_config(state, explicit)
    assert runtime['data']['root'] == str(tmp_path / 'requested-data')
    assert runtime['output_root'] == str(tmp_path / 'requested-runs')
    assert runtime['training']['seed'] == state['config']['training']['seed']


def test_absent_optional_trust_manifest_keeps_safe_loading(tmp_path, monkeypatch):
    from utils import checkpoint
    monkeypatch.setattr(checkpoint, 'DEFAULT_MANIFEST', tmp_path / 'not-shipped.json')
    assert checkpoint._read_manifest(None) == {}
    # Missing pretrained files have an actionable message, with no unsafe fallback.
    with pytest.raises(FileNotFoundError, match='SAGE_CD_CHECKPOINT'):
        checkpoint.load_checkpoint(tmp_path / 'not-shipped.pt')


def test_verify_release_help_and_missing_manifest_do_not_need_dataset(tmp_path):
    spec = importlib.util.spec_from_file_location('sage_verify_paths_test', PROJECT / 'tools/verify_release.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with pytest.raises(SystemExit) as help_exit:
        module.main(['--help'])
    assert help_exit.value.code == 0
    with pytest.raises(SystemExit) as absent_exit:
        module.main(['--manifest', str(tmp_path / 'missing.json'), '--output', str(tmp_path / 'report.json'), '--load-only'])
    assert absent_exit.value.code == 2
    assert not (tmp_path / 'report.json').exists()
