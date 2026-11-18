"""Self-contained final-model contracts; no historical checkout is required.

The seeded state digests were recorded from the frozen training implementation
and independently matched, including all retained deletion tensors and the
post-constructor RNG state, before this clean release was assembled.
"""
import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import (
    build_model, SAGE_CD_MODEL_NAMES, SAGE_CD_DELETION_MODEL_NAMES, LEGACY_MODEL_NAME_MAP,
    SAGECD, FastSAGECDInference, PRIOR_CENTER,
    local_rbf_prior_basis,
)
from models.components import EDGE_OFFSETS, coupled_graph_correction, jacobi_graph


EXPECTED = {
    'sage_cd': (5012608, '92f0c91ab0565887c2cd7eb6f45c9e8cbcb4050ccf2be688f6557c8785ec9a9f'),
    'sage_cd_delete_jdr': (4795660, '766e505033f58c7b61c1971b5c05e9c328417629af09714bca865e207755c43e'),
    'sage_cd_delete_oagi': (5011719, '750cfe4f2ef0ba8ccad945395a192e5d967d1ad0b86a47fa20d4c3815883889c'),
    'sage_cd_delete_lrbp': (5008911, '92155045b41d67043e3424df19ad575d347a8103353efcbf3d168a36dd5011c1'),
}


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def state_digest(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def image(channels=13, height=32, width=32):
    result = torch.rand((1, channels, height, width), generator=torch.Generator().manual_seed(63))
    result[..., :2, :3] = 0
    return result


@pytest.mark.parametrize('name', SAGE_CD_MODEL_NAMES)
def test_frozen_seed42_state_names_shapes_values_and_parameter_counts(name):
    torch.manual_seed(42)
    model = build_model(name)
    count, digest = EXPECTED[name]
    assert sum(parameter.numel() for parameter in model.parameters()) == count
    assert state_digest(model.state_dict()) == digest
    assert model.core_module_names == model.core_modules
    assert len(model.core_modules) == (3 if name == 'sage_cd' else 2)
    assert model.ablation_metadata['allocated_parameter_count'] == count
    fresh = build_model(name)
    assert not fresh.load_state_dict(model.state_dict(), strict=True).missing_keys
    assert state_digest(fresh.state_dict()) == digest


@pytest.mark.parametrize('name', SAGE_CD_DELETION_MODEL_NAMES)
def test_true_deletions_preserve_retained_initialization_and_rng(name):
    torch.manual_seed(42)
    full = build_model()
    rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    deletion = build_model(name)
    assert torch.equal(rng, torch.get_rng_state())
    full_state = full.state_dict()
    assert all(torch.equal(full_state[key], value) for key, value in deletion.state_dict().items())
    absent = deletion.ablation_metadata['removed_state_prefixes']
    assert all(not any(key.startswith(prefix) for prefix in absent) for key in deletion.state_dict())
    assert deletion.ablation_metadata['removed_parameter_count'] == 5012608 - EXPECTED[name][0]
    if name.endswith('oagi'):
        assert not hasattr(deletion, 'oagi')
        assert deletion.ablation_metadata['structurally_inactive_parameter_count'] == 1320
        assert deletion.ablation_metadata['structurally_active_parameter_count'] == EXPECTED[name][0] - 1320


@pytest.mark.parametrize('name', SAGE_CD_MODEL_NAMES)
@pytest.mark.parametrize('channels,height,width', [(12, 17, 19), (13, 33, 35), (13, 1, 1)])
def test_output_shapes_padding_finite_and_input_unchanged(name, channels, height, width):
    model = build_model(name, channels).eval()
    inputs = image(channels, height, width)
    original = inputs.clone()
    with torch.no_grad():
        logits = model(inputs)
    assert logits.shape == (1, 1, height, width)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert torch.equal(inputs, original)


@pytest.mark.parametrize('name', SAGE_CD_MODEL_NAMES)
def test_twelve_channel_is_exactly_neutral_thirteen_channel(name):
    torch.manual_seed(41)
    model = build_model(name).eval()
    optical = image(12, 17, 19)
    present = optical.abs().sum(1, keepdim=True) > 0
    neutral = torch.cat((optical, present * PRIOR_CENTER), 1)
    with torch.no_grad():
        first, second = model(optical), model(neutral)
    assert torch.equal(first, second)
    torch.manual_seed(41)
    source12 = build_model(name, 12)
    assert all(torch.equal(value, source12.state_dict()[key]) for key, value in model.state_dict().items())


@pytest.mark.parametrize('name', SAGE_CD_MODEL_NAMES)
def test_backpropagation_is_finite_with_declared_inactive_routes(name):
    model = build_model(name)
    inputs = image().requires_grad_()
    model(inputs).square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    if name.endswith('oagi'):
        # Removing the graph leaves the original 1,320 coefficient output
        # parameters allocated for paired initialization, with exact zero grad.
        assert not model.napm.coefficients[1].weight.grad[8:].count_nonzero()
        assert not model.napm.coefficients[1].bias.grad[8:].count_nonzero()


def test_rbf_neutral_and_absence_zero_real_low_score_retained():
    offset = torch.tensor([[[[0., -PRIOR_CENTER, .8, .7]]]])
    present = torch.tensor([[[[True, True, False, False]]]])
    basis = local_rbf_prior_basis(offset, present)
    assert basis.shape == (1, 8, 1, 4)
    assert not basis[..., 0].count_nonzero()
    assert basis[..., 1].abs().sum() > 0
    assert not basis[..., 2:].count_nonzero()


@pytest.mark.parametrize('dtype,atol,rtol', [(torch.float32, 2e-6, 2e-5), (torch.float64, 4e-15, 3e-14)])
@pytest.mark.parametrize('steps', [0, 1, 4, 9])
def test_direct_graph_matches_coupled_recurrence(dtype, atol, rtol, steps):
    generator = torch.Generator().manual_seed(182)
    shape = (2, 1, 5, 7)
    unary = torch.randn(shape, dtype=dtype, generator=generator) * 4
    precision = .5 + torch.rand(shape, dtype=dtype, generator=generator)
    du = torch.randn(shape, dtype=dtype, generator=generator).tanh()
    da = .5 * precision * torch.randn(shape, dtype=dtype, generator=generator).tanh()
    weights = tuple(.5 * torch.rand((2, 1, 5-dy, 7-abs(dx)), dtype=dtype, generator=generator) for dy, dx in EDGE_OFFSETS)
    shifts = tuple(.75 * value * torch.randn(value.shape, dtype=dtype, generator=generator).tanh() for value in weights)
    base, delta = coupled_graph_correction(unary, precision, weights, du, da, shifts, steps)
    direct = jacobi_graph(unary + du, precision + da, tuple(w + dw for w, dw in zip(weights, shifts)), steps)
    torch.testing.assert_close(direct, base + delta, atol=atol, rtol=rtol)


@pytest.mark.parametrize('channels,height,width', [(12, 32, 32), (13, 32, 32), (12, 17, 19), (13, 33, 35), (13, 1, 1)])
def test_fast_eval_compatible_no_parameter_mode_rng_or_diagnostic_mutation(channels, height, width):
    torch.manual_seed(41)
    source = build_model(in_channels=channels).eval()
    with torch.no_grad():
        source.napm.coefficients[-1].weight.mul_(8)
        source.napm.coefficients[-1].bias.normal_(0, .4)
        expected = source(image(channels, height, width))
    diagnostics = dict(source.last_prior_diagnostics)
    before = state_digest(source.state_dict())
    modes = [module.training for module in source.modules()]
    rng = torch.get_rng_state().clone()
    adapter = FastSAGECDInference(source)
    with torch.no_grad():
        actual = adapter(image(channels, height, width).requires_grad_())
    assert not actual.requires_grad
    assert actual.grad_fn is None
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert state_digest(source.state_dict()) == before
    assert torch.equal(rng, torch.get_rng_state())
    assert [module.training for module in source.modules()] == modes
    assert len(list(source.parameters())) == len(list(adapter.parameters()))
    assert all(first is second for first, second in zip(source.parameters(), adapter.parameters()))
    assert all(source.last_prior_diagnostics[key] is value for key, value in diagnostics.items())
    assert not adapter.diagnostics_available
    assert not hasattr(adapter, 'last_prior_diagnostics')


def test_fast_inference_safety_guards():
    with pytest.raises(TypeError, match='full'):
        FastSAGECDInference(build_model(SAGE_CD_DELETION_MODEL_NAMES[0]).eval())
    source = build_model()
    with pytest.raises(ValueError, match='eval'):
        FastSAGECDInference(source)
    source.eval()
    adapter = FastSAGECDInference(source)
    assert adapter.eval() is adapter
    with pytest.raises(RuntimeError, match='eval-only'):
        adapter.train()
    with pytest.raises(ValueError, match='boolean'):
        adapter.train(0)
    with pytest.raises(RuntimeError, match='no_grad'):
        adapter(image())
    source.napm.coefficients.train()
    with pytest.raises(RuntimeError, match='eval'):
        adapter.eval()
    with pytest.raises(RuntimeError, match='eval'):
        adapter(image())


@pytest.mark.parametrize('channels', [0, 11, 14, True, 13.0, None])
def test_invalid_construction(channels):
    with pytest.raises(ValueError, match='12 or 13'):
        build_model(in_channels=channels)


@pytest.mark.parametrize('shape', [(1, 11, 32, 32), (1, 14, 32, 32), (0, 13, 32, 32), (1, 13, 0, 32), (1, 13, 32)])
def test_invalid_forward_shapes(shape):
    model = build_model().eval()
    with torch.no_grad(), pytest.raises(ValueError):
        model(torch.zeros(shape))
    adapter = FastSAGECDInference(model)
    with torch.no_grad(), pytest.raises(ValueError):
        adapter(torch.zeros(shape))


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match='Unknown final model'):
        build_model('obsolete_model')


@pytest.mark.parametrize('legacy,canonical', LEGACY_MODEL_NAME_MAP.items())
def test_existing_checkpoint_name_aliases_share_canonical_class_rng_and_weights(legacy, canonical):
    torch.manual_seed(42)
    model = build_model(legacy)
    rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    canonical_model = build_model(canonical)
    assert type(model) is type(canonical_model)
    assert torch.equal(rng, torch.get_rng_state())
    assert state_digest(model.state_dict()) == state_digest(canonical_model.state_dict())
    assert model.ablation_metadata['name'] == canonical
    assert legacy in model.ablation_metadata['legacy_config_aliases']
    if canonical == 'sage_cd':
        assert isinstance(model, SAGECD)
        assert model.ablation_metadata['display_name'] == 'SAGE-CD'
