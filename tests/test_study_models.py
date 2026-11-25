"""Opt-in study variants preserve the frozen baseline and native safety rules."""
import copy
import itertools
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import (build_model, SAGECD, SAGECDStudy, FastSAGECDInference,
                    STUDY_OPTION_DEFAULTS, canonical_study_options, PRIOR_CENTER)
from models.sage_cd import local_rbf_prior_basis
from utils.checkpoint import canonical_architecture, save_native_checkpoint, load_checkpoint, load_model_weights
from utils.engine import make_model


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def image():
    x = torch.rand((1, 13, 32, 32), generator=torch.Generator().manual_seed(17))
    x[..., :2, :3] = 0
    return x


def test_explicit_default_study_settings_are_the_unchanged_baseline():
    assert canonical_study_options(STUDY_OPTION_DEFAULTS) == {}
    architecture = canonical_architecture({'name': 'sage_cd', 'in_channels': 13,
                                           'study_options': dict(STUDY_OPTION_DEFAULTS)})
    assert architecture == {'name': 'sage_cd', 'in_channels': 13}
    torch.manual_seed(42); baseline = build_model(); rng = torch.get_rng_state().clone()
    torch.manual_seed(42); requested = build_model(study_options=dict(STUDY_OPTION_DEFAULTS))
    assert type(requested) is type(baseline) is SAGECD
    assert torch.equal(rng, torch.get_rng_state())
    assert baseline.state_dict().keys() == requested.state_dict().keys()
    assert all(torch.equal(v, requested.state_dict()[k]) for k, v in baseline.state_dict().items())


@pytest.mark.parametrize('flags', list(itertools.product((False, True), repeat=3)))
def test_all_eight_factorial_combinations_have_real_paths_and_finite_gradients(flags):
    options = dict(zip(('enable_jdr', 'enable_oagi', 'enable_lrbp'), flags))
    torch.manual_seed(42); full = build_model(); rng = torch.get_rng_state().clone()
    torch.manual_seed(42); model = build_model(study_options=options)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, full.state_dict()[k]) for k, v in model.state_dict().items())
    assert model.core_modules == tuple(name for name, enabled in zip(('JDR','OAGI','LRBP'),flags) if enabled)
    assert hasattr(model.jdr, 'common_regression') == flags[0]
    assert hasattr(model, 'oagi') == flags[1]
    assert hasattr(model, 'napm') == flags[2]
    x = image().requires_grad_(); output = model(x)
    assert output.shape == (1,1,32,32) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if not flags[2]:
        assert not x.grad[:,12:].count_nonzero()
    elif not flags[1]:
        assert model.ablation_metadata['active_lrbp_routes'] == ['unary']
        assert model.ablation_metadata['structurally_inactive_parameter_count'] == 1320
        assert not model.napm.coefficients[-1].weight.grad[8:].count_nonzero()


@pytest.mark.parametrize('module', ['jdr','oagi','lrbp'])
def test_factorial_single_deletions_match_the_existing_deletions_exactly(module):
    torch.manual_seed(52); original = build_model('sage_cd_delete_' + module).eval()
    torch.manual_seed(52); study = build_model(study_options={'enable_' + module: False}).eval()
    assert original.state_dict().keys() == study.state_dict().keys()
    assert all(torch.equal(v, study.state_dict()[k]) for k,v in original.state_dict().items())
    with torch.no_grad():
        assert torch.equal(original(image()), study(image()))


@pytest.mark.parametrize('key,values', [
    ('jdr_window',(3,7)), ('graph_steps',(0,1,2,3,8)), ('graph_neighbors',(4,)),
    ('lrbp_basis_count',(4,12)), ('lrbp_bandwidth',(.1,.25)),
])
def test_each_nondefault_sensitivity_setting_executes_and_is_canonical(key, values):
    for value in values:
        architecture = canonical_architecture({'name':'sage_cd','in_channels':13,
                                               'study_options':{key:value}})
        assert architecture['study_options'] == {key:value}
        model = make_model({'model':architecture},torch.device('cpu')).eval()
        assert isinstance(model,SAGECDStudy)
        with torch.no_grad():
            output = model(image())
        assert output.shape == (1,1,32,32) and torch.isfinite(output).all()
        if key == 'jdr_window':
            assert all(c.window == value for c in model.jdr.common_regression)
        if key == 'graph_steps':
            assert model.oagi.steps == model.napm.steps == value
        if key == 'lrbp_basis_count':
            assert model.napm.coefficients[-1].out_channels == 6*value
            assert sum(p.numel() for p in model.parameters()) == 5012608+6*(value-8)*33


@pytest.mark.parametrize('count', [4,8,12])
@pytest.mark.parametrize('bandwidth', [.1,.15,.25])
def test_variable_rbf_bases_keep_exact_neutral_zero_and_real_low_scores(count, bandwidth):
    offset = torch.tensor([[[[0.,-PRIOR_CENTER,.8]]]])
    present = torch.tensor([[[[True,True,False]]]])
    basis = local_rbf_prior_basis(offset,present,count,bandwidth)
    assert basis.shape == (1,count,1,3)
    assert not basis[...,0].count_nonzero() and not basis[...,2].count_nonzero()
    assert basis[...,1].abs().sum() > 0


def test_four_neighbor_graph_and_declared_inactive_routes_are_real():
    model = build_model(study_options={'graph_neighbors':4})
    x=image(); u,d,r=model.jdr(x[:,:6],x[:,6:12])
    precision, weights=model.oagi.graph(d,r)
    assert (precision > 0).all()
    assert all((w > 0).all() for w in weights[:2])
    assert all(not w.count_nonzero() for w in weights[2:])
    model(x).square().mean().backward()
    assert not model.oagi.conductance_raw.grad[2:].count_nonzero()
    assert not model.oagi.bandwidth_raw.grad[2:].count_nonzero()
    assert not model.napm.coefficients[-1].weight.grad[32:].count_nonzero()
    assert model.ablation_metadata['structurally_inactive_parameter_count'] == 4+16*33


def test_zero_step_sensitivity_is_unary_only_and_records_inactive_graph_parameters():
    torch.manual_seed(9); zero = build_model(study_options={'graph_steps':0}).eval()
    torch.manual_seed(9); deletion = build_model('sage_cd_delete_oagi').eval()
    with torch.no_grad():
        assert torch.equal(zero(image()),deletion(image()))
    zero(image()).square().mean().backward()
    assert all(p.grad is None for p in zero.oagi.parameters())
    assert not zero.napm.coefficients[-1].weight.grad[8:].count_nonzero()
    assert zero.ablation_metadata['active_lrbp_routes'] == ['unary']
    assert zero.ablation_metadata['structurally_inactive_parameter_count'] == 889+1320


def test_study_checkpoint_roundtrip_keeps_options_and_strict_tensor_identity(tmp_path):
    architecture=canonical_architecture({'name':'sage_cd','in_channels':13,'study_options':{
        'jdr_window':3,'graph_neighbors':4,'lrbp_basis_count':4,'lrbp_bandwidth':.25}})
    config={'model':architecture,'data':{'normalization':'per_patch_minmax'},'training':{'seed':42}}
    model=make_model(config,torch.device('cpu')).eval()
    state={'config':config,'architecture':architecture,'signature':{'architecture':architecture},
           'execution':{'amp_enabled':False,'amp_dtype':'float32','grad_scaler_enabled':False},
           'epoch':1,'model_state':copy.deepcopy(model.state_dict()),'scaler_state':{}}
    path=tmp_path/'study-native.pt';save_native_checkpoint(path,state)
    loaded=load_checkpoint(path)
    assert loaded['architecture'] == architecture == loaded['config']['model']
    restored=make_model(loaded['config'],torch.device('cpu')).eval()
    load_model_weights(restored,loaded)
    with torch.no_grad():
        assert torch.equal(model(image()),restored(image()))
    with pytest.raises(ValueError,match='tensor identity'):
        load_model_weights(build_model(),loaded)
    with pytest.raises(TypeError,match='full'):
        FastSAGECDInference(restored)


@pytest.mark.parametrize('options', [
    {'unknown':True}, {'enable_jdr':0}, {'jdr_window':2}, {'graph_steps':True},
    {'graph_steps':5}, {'graph_neighbors':6}, {'lrbp_basis_count':1},
    {'lrbp_bandwidth':float('nan')}, {'lrbp_bandwidth':True},
    {'enable_jdr':False,'jdr_window':3}, {'enable_oagi':False,'graph_steps':1},
    {'enable_lrbp':False,'lrbp_basis_count':12},
])
def test_invalid_or_inapplicable_study_settings_are_rejected(options):
    with pytest.raises(ValueError,match='study|module'):
        canonical_architecture({'name':'sage_cd','in_channels':13,'study_options':options})


def test_study_options_cannot_silently_change_published_or_canonical_deletion_models():
    for name in ['bit','sage_cd_delete_jdr']:
        with pytest.raises(ValueError,match='only for sage_cd'):
            canonical_architecture({'name':name,'in_channels':13,'study_options':{'graph_steps':2}})


def test_actual_mechanism_export_reconstructs_forward_and_neutral_zero_without_masking_graph():
    import numpy as np
    from tools.supplement_mechanism import capture_mechanism
    model=build_model().eval()
    valid=torch.ones(32,32,dtype=torch.bool);valid[:2,:3]=False
    maps,meta=capture_mechanism(model,image(),valid)
    assert meta['original_forward_exact_parity'] and meta['neutral_correction_exact_zero']
    assert meta['external_valid_pixels']==32*32-6
    assert maps['graph_normalized_key_16'].shape==(16,32,32)
    assert maps['lrbp_basis_8'].shape==(8,32,32)
    assert maps['lrbp_coefficients_48'].shape==(48,32,32)
    assert maps['lrbp_potentials_6'].shape==(6,32,32)
    assert maps['base_iterates_0_4'].shape==(5,32,32)
    assert np.array_equal(maps['base_iterates_0_4'][0],maps['unary'])
    assert np.array_equal(maps['prior_difference_iterates_0_4'][0],maps['lrbp_unary_shift'])
    assert np.array_equal(maps['perturbed_iterates_0_4'][-1],maps['output_logit'])
    # Invalid-domain edges are retained in the actual graph, not erased for export.
    assert np.all(maps['graph_weight_horizontal'][:2,:2]>0)
    assert len(meta['optical_trace'])==len(meta['perturbed_trace'])==5
    assert 'not the energy of a masked graph' in meta['trace_reporting_domain']
    for name in ('common','difference','aligned','innovation'):
        assert maps[f'jdr_s1_{name}_channel_mean'].shape==(16,16)
        assert np.all(maps[f'jdr_s1_{name}_channel_rms']>=0)


@pytest.mark.parametrize('steps,neighbors,count',[(1,4,8),(2,8,8),(3,4,4)])
def test_mechanism_trace_follows_actual_step_count_and_keeps_inactive_diagonals_zero(steps,neighbors,count):
    import numpy as np
    from tools.supplement_mechanism import capture_mechanism
    model=build_model(study_options={'graph_steps':steps,'graph_neighbors':neighbors,
                                     'lrbp_basis_count':count}).eval()
    x=image()
    maps,meta=capture_mechanism(model,x,x[0,:12].abs().sum(0)>0)
    assert meta['original_forward_exact_parity'] and meta['neutral_correction_exact_zero']
    assert meta['graph_steps']==steps and meta['graph_neighbors']==neighbors
    assert [item['step'] for item in meta['optical_trace']]==list(range(steps+1))
    assert maps[f'lrbp_basis_{count}'].shape==(count,32,32)
    assert maps[f'lrbp_coefficients_{6*count}'].shape==(6*count,32,32)
    assert maps[f'base_iterates_0_{steps}'].shape==(steps+1,32,32)
    assert np.array_equal(maps[f'perturbed_iterates_0_{steps}'][-1],maps['output_logit'])
    for diagonal in ('diagonal_down_right','diagonal_down_left'):
        assert np.any(maps[f'graph_weight_{diagonal}'])==(neighbors==8)
        if neighbors==4:
            assert not np.any(maps[f'lrbp_edge_shift_{diagonal}'])


@pytest.mark.parametrize('options,message',[({'enable_jdr':False},'full'),({'graph_steps':0},'positive')])
def test_mechanism_export_demands_full_model_and_a_real_graph(options,message):
    from tools.supplement_mechanism import capture_mechanism
    with pytest.raises(ValueError,match=message):
        capture_mechanism(build_model(study_options=options).eval(),image(),torch.ones(32,32,dtype=torch.bool))


def test_mechanism_case_selection_is_reference_only_stable_and_distinct():
    import numpy as np
    from tools.supplement_mechanism import select_cases
    class SelectionData:
        split='test'
        rows=[{'id':f'p{i}','event':'event','row':i,'col':0} for i in range(4)]
        def read(self,row,role):
            values=np.ones((1,4,4),dtype=np.uint8)
            if role=='label':
                values[:]=0;values.reshape(-1)[:int(row['id'][1:])+1]=1
            return values
    first=select_cases(SelectionData());second=select_cases(SelectionData())
    assert first==second
    assert len(first['cases'])==len({c['id'] for c in first['cases']})==3
    assert not first['prediction_or_seed_used_for_selection']
