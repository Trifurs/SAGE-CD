"""Checkpoint safety, strict legacy compatibility and native resume tests."""
from pathlib import Path
import copy
import importlib.util
import random

import numpy as np
import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "release_checkpoint", Path(__file__).resolve().parents[1] / "utils" / "checkpoint.py")
checkpoint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checkpoint)


def native_state(model=None):
    model = model if model is not None else torch.nn.Linear(3, 2)
    architecture = {"name": "sage_cd", "in_channels": 13}
    config = {"model": architecture, "data": {"normalization": "per_patch_minmax"},
              "training": {"seed": 42}, "loss": {"name": "bce"}}
    generator = torch.Generator().manual_seed(2026)
    return {
        "config": config, "architecture": architecture,
        "signature": {"architecture": architecture, "data_identity": {"sha256": "fixed-data"},
                      "implementation": {"sha256": "fixed-source"}, "training": {"seed": 42}},
        "execution": {"amp_enabled": False, "amp_dtype": "float32", "grad_scaler_enabled": False},
        "epoch": 1, "model_state": copy.deepcopy(model.state_dict()),
        "optimizer_state": {"state": {}, "param_groups": [{"lr": .1, "params": [0, 1]}]},
        "scheduler_state": {"last_epoch": 1}, "scaler_state": {},
        "rng_state": checkpoint.capture_rng(generator),
        "validation_generator": generator.get_state(),
        "history": [{"epoch": 1}], "best_epoch": 1, "best_val_unique_iou": .6,
        "stale_epochs": 0, "selection_run": {"status": "running", "completed_epoch": 1,
                                                   "best_epoch": 1, "epochs_budget": 5},
    }


def legacy_state():
    state = native_state()
    state["checkpoint_version"] = 5
    state["architecture"] = {"name": "terrain_graph_local_rbf", "in_channels": 13}
    state["config"]["model"] = copy.deepcopy(state["architecture"])
    state["config"]["data"]["susceptibility_exposure"] = "observed"
    state["signature"]["architecture"] = copy.deepcopy(state["architecture"])
    for key in ("implementation", "pipeline_implementation", "training_implementation",
                "backend", "data_identity", "training", "rows"):
        state["signature"][key] = {"identity": key}
    state["signature"]["objective"] = state["config"]["loss"]
    state["config_hash"] = checkpoint.stable_hash(state["config"])
    state["incomplete_smoke"] = False
    state["max_batches"] = None
    state["threshold"] = .5
    state["selection_split"] = "val"
    state["selection_run"] = {"status": "complete", "best_epoch": 1,
                              "completed_epoch": 3, "epochs_budget": 5,
                              "best_val_unique_iou": .6}
    state["history"] = [{"epoch": 1, "validation": {"unique_pixel": {"iou": .6}}}]
    # The exact reason old checkpoints cannot use the safe native reader.
    state["rng_state"]["numpy"] = np.random.get_state()
    return state


def register_legacy(tmp_path):
    path = tmp_path / "best.pt"
    torch.save(legacy_state(), path)
    sha = checkpoint.sha256_file(path)
    entry = checkpoint.make_legacy_manifest_entry(path, sha,
        source_record={"checkpoint_sha256": sha, "key": "main/observed/seed42"})
    manifest = {"schema_version": 1, "kind": checkpoint.MANIFEST_KIND, "checkpoints": [entry]}
    return path, manifest


def test_registered_legacy_is_strictly_verified_and_path_independent(tmp_path):
    path, manifest = register_legacy(tmp_path)
    other = tmp_path / "externally-supplied.pt"
    other.write_bytes(path.read_bytes())
    loaded = checkpoint.load_checkpoint(other, trust_manifest=manifest)
    assert loaded["_checkpoint_format"] == "legacy_v5"
    assert loaded["architecture"]["name"] == "terrain_graph_local_rbf"
    assert checkpoint.canonical_architecture(loaded["architecture"]) == {
        "name": "sage_cd", "in_channels": 13}
    assert loaded["signature"]["pipeline_implementation"] == {"identity": "pipeline_implementation"}
    model = torch.nn.Linear(3, 2)
    checkpoint.load_model_weights(model, loaded)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in loaded["model_state"].items())


def test_legacy_is_never_training_resume(tmp_path, monkeypatch):
    path, manifest = register_legacy(tmp_path)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Resume must reject before unpickling"))
    with pytest.raises(ValueError, match="weights-only initialization"):
        checkpoint.load_checkpoint(path, trust_manifest=manifest, for_resume=True)


def test_unregistered_old_pickle_has_no_unsafe_fallback(tmp_path, monkeypatch):
    path, _ = register_legacy(tmp_path)
    original = torch.load
    calls = []
    def reader(*args, **kwargs):
        calls.append(kwargs["weights_only"])
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", reader)
    with pytest.raises(ValueError, match="safe reader"):
        checkpoint.load_checkpoint(path, trust_manifest={"schema_version": 1,
            "kind": checkpoint.MANIFEST_KIND, "checkpoints": []})
    assert calls == [True]


@pytest.mark.parametrize("field", ["signature_digest", "config_digest", "tensor_metadata_digest",
                                    "execution_digest", "selection_digest", "selected_epoch", "architecture"])
def test_legacy_manifest_rejects_altered_identity(tmp_path, field):
    path, manifest = register_legacy(tmp_path)
    manifest["checkpoints"][0][field] = "changed"
    with pytest.raises(ValueError, match="manifest identity"):
        checkpoint.load_checkpoint(path, trust_manifest=manifest)


def test_registration_requires_frozen_sha_and_formal_best(tmp_path):
    path, _ = register_legacy(tmp_path)
    with pytest.raises(ValueError, match="differs from frozen"):
        checkpoint.make_legacy_manifest_entry(path, "0" * 64)
    state = legacy_state()
    state["incomplete_smoke"] = True
    torch.save(state, path)
    with pytest.raises(ValueError, match="completed formal"):
        checkpoint.make_legacy_manifest_entry(path, checkpoint.sha256_file(path))


def test_manifest_rejects_duplicate_or_wrong_schema(tmp_path):
    path, manifest = register_legacy(tmp_path)
    manifest["checkpoints"].append(manifest["checkpoints"][0])
    with pytest.raises(ValueError, match="duplicate"):
        checkpoint.load_checkpoint(path, trust_manifest=manifest)
    manifest["kind"] = "unrelated"
    with pytest.raises(ValueError, match="schema"):
        checkpoint.load_checkpoint(path, trust_manifest=manifest)


def test_strict_model_tensor_identity_rejects_dtype_and_keys_before_mutation():
    model = torch.nn.Linear(3, 2)
    state = native_state(model)
    before = copy.deepcopy(model.state_dict())
    state["model_state"]["weight"] = state["model_state"]["weight"].double()
    with pytest.raises(ValueError, match="tensor identity"):
        checkpoint.load_model_weights(model, state)
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
    state = native_state(model)
    del state["model_state"]["bias"]
    with pytest.raises(ValueError, match="missing"):
        checkpoint.load_model_weights(model, state)


def test_native_safe_roundtrip_and_identity_checked_resume(tmp_path, monkeypatch):
    state = native_state()
    path = tmp_path / "last.pt"
    checkpoint.save_native_checkpoint(path, state)
    original = torch.load
    calls = []
    def reader(*args, **kwargs):
        calls.append(kwargs["weights_only"])
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", reader)
    loaded = checkpoint.load_checkpoint(path, for_resume=True)
    assert calls == [True]
    assert checkpoint.validate_resume_checkpoint(loaded, state["signature"]) is loaded
    expected = copy.deepcopy(state["signature"])
    expected["data_identity"] = {"sha256": "changed-data"}
    with pytest.raises(ValueError, match="resume identity differs"):
        checkpoint.validate_resume_checkpoint(loaded, expected)
    with pytest.raises(ValueError, match="execution"):
        checkpoint.validate_resume_checkpoint(loaded, execution={"different": True})


@pytest.mark.parametrize("key", ["rng_state", "scheduler_state", "optimizer_state", "validation_generator", "history"])
def test_native_weights_can_load_but_incomplete_resume_rejected(tmp_path, key):
    state = native_state()
    state.pop(key)
    path = tmp_path / "weights.pt"
    checkpoint.save_native_checkpoint(path, state)
    checkpoint.load_checkpoint(path)
    with pytest.raises(ValueError, match="missing state"):
        checkpoint.load_checkpoint(path, for_resume=True)


def test_native_rejects_numpy_objects_and_old_names(tmp_path):
    state = native_state()
    state["rng_state"]["numpy"] = np.random.get_state()
    with pytest.raises(ValueError, match="Unsafe native"):
        checkpoint.save_native_checkpoint(tmp_path / "bad.pt", state)
    state = native_state()
    state["architecture"]["name"] = "terrain_graph_local_rbf"
    with pytest.raises(ValueError, match="canonical"):
        checkpoint.save_native_checkpoint(tmp_path / "old.pt", state)
    assert not list(tmp_path.glob("*.tmp"))


def test_native_tampered_digest_or_unknown_version_rejected(tmp_path):
    path = tmp_path / "bad.pt"
    checkpoint.save_native_checkpoint(path, native_state())
    state = torch.load(path, weights_only=True)
    state["signature"]["data_identity"] = {"sha256": "tampered"}
    torch.save(state, path)
    with pytest.raises(ValueError, match="digest mismatch"):
        checkpoint.load_checkpoint(path)


def test_safe_rng_roundtrip_repeats_python_numpy_torch_and_loaders():
    generator = torch.Generator().manual_seed(120)
    validation = torch.Generator().manual_seed(121)
    state = checkpoint.capture_rng(generator, validation)
    expected = (random.random(), np.random.random(4), torch.rand(4),
                torch.rand(4, generator=generator), torch.rand(4, generator=validation))
    checkpoint.restore_rng(state, generator, validation)
    actual = (random.random(), np.random.random(4), torch.rand(4),
              torch.rand(4, generator=generator), torch.rand(4, generator=validation))
    assert expected[0] == actual[0]
    assert np.array_equal(expected[1], actual[1])
    assert all(torch.equal(a, b) for a, b in zip(expected[2:], actual[2:]))


def test_native_resume_reproduces_next_optimizer_update(tmp_path):
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9)
    generator = torch.Generator().manual_seed(2026)
    def update(target, opt):
        opt.zero_grad()
        x = torch.rand(4, 3, generator=generator)
        loss = target(x).square().mean() + target(torch.rand(4, 3)).square().mean()
        loss.backward()
        opt.step()
    update(model, optimizer)
    scheduler.step()
    state = native_state(model)
    state.update(optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                 rng_state=checkpoint.capture_rng(generator))
    path = tmp_path / "last.pt"
    checkpoint.save_native_checkpoint(path, state)
    update(model, optimizer)
    scheduler.step()
    expected = copy.deepcopy(model.state_dict())
    loaded = checkpoint.load_checkpoint(path, for_resume=True)
    resumed = torch.nn.Linear(3, 2)
    checkpoint.load_model_weights(resumed, loaded)
    opt = torch.optim.AdamW(resumed.parameters(), lr=.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.9)
    opt.load_state_dict(loaded["optimizer_state"])
    sched.load_state_dict(loaded["scheduler_state"])
    checkpoint.restore_rng(loaded["rng_state"], generator)
    update(resumed, opt)
    sched.step()
    assert all(torch.equal(value, resumed.state_dict()[name]) for name, value in expected.items())
    assert optimizer.param_groups[0]["lr"] == opt.param_groups[0]["lr"]


@pytest.mark.parametrize("old,new", checkpoint.ARCHITECTURE_ALIASES.items())
def test_architecture_alias_is_explicit_and_nonmutating(old, new):
    architecture = {"name": old, "in_channels": 13}
    assert checkpoint.canonical_architecture(architecture) == {"name": new, "in_channels": 13}
    assert architecture["name"] == old


@pytest.mark.parametrize("name", sorted(checkpoint.COMPARISON_ARCHITECTURES))
@pytest.mark.parametrize("in_channels", (12, 13))
def test_native_comparison_checkpoints_are_supported(tmp_path, name, in_channels):
    state = native_state()
    architecture = {"name": name, "in_channels": in_channels}
    state["architecture"] = copy.deepcopy(architecture)
    state["config"]["model"] = copy.deepcopy(architecture)
    state["signature"]["architecture"] = copy.deepcopy(architecture)
    path = tmp_path / (name + ".pt")
    checkpoint.save_native_checkpoint(path, state)
    loaded = checkpoint.load_checkpoint(path, for_resume=True)
    checkpoint.validate_resume_checkpoint(loaded, state["signature"])
    assert checkpoint.canonical_architecture(loaded["architecture"]) == architecture


def test_sage_cd_remains_13_channels_only():
    with pytest.raises(ValueError, match="outside this final release"):
        checkpoint.canonical_architecture({"name": "sage_cd", "in_channels": 12})


def test_scheduler_infinity_sentinel_is_safe_but_nan_history_is_rejected(tmp_path):
    state = native_state()
    state["scheduler_state"] = {"plateau": {"best": float("-inf"), "mode_worse": float("-inf")}}
    path = tmp_path / "warmup.pt"
    checkpoint.save_native_checkpoint(path, state)
    loaded = checkpoint.load_checkpoint(path, for_resume=True)
    assert loaded["scheduler_state"]["plateau"]["mode_worse"] == float("-inf")
    state["history"][0]["loss"] = float("nan")
    with pytest.raises(ValueError, match="Non-finite value"):
        checkpoint.save_native_checkpoint(tmp_path / "nan.pt", state)


@pytest.mark.parametrize("name", list(checkpoint.ARCHITECTURE_ALIASES) +
                         sorted(checkpoint.COMPARISON_ARCHITECTURES))
@pytest.mark.parametrize("exposure", ("observed", "neutral", "shuffled"))
def test_final_legacy_architectures_and_exposures_register_strictly(tmp_path, name, exposure):
    state = legacy_state()
    state["architecture"]["name"] = name
    state["config"]["model"] = copy.deepcopy(state["architecture"])
    state["signature"]["architecture"] = copy.deepcopy(state["architecture"])
    state["config"]["data"]["susceptibility_exposure"] = exposure
    state["config_hash"] = checkpoint.stable_hash(state["config"])
    path = tmp_path / "best.pt"
    torch.save(state, path)
    sha = checkpoint.sha256_file(path)
    source = {"checkpoint_sha256": sha, "model": name, "seed": 42,
              "selected_epoch": 1, "exposure": exposure}
    entry = checkpoint.make_legacy_manifest_entry(path, sha, source_record=source)
    manifest = {"schema_version": 1, "kind": checkpoint.MANIFEST_KIND, "checkpoints": [entry]}
    loaded = checkpoint.load_checkpoint(path, trust_manifest=manifest)
    assert loaded["config"]["data"]["susceptibility_exposure"] == exposure
    manifest["checkpoints"][0]["source_record"]["exposure"] = "different"
    with pytest.raises(ValueError, match="source record disagrees"):
        checkpoint.load_checkpoint(path, trust_manifest=manifest)


WINDOW_KEY = "network.fixed_encoder.change_detector.3.auto_window"


def _dml_window_model(parameter=False):
    window = torch.nn.Module()
    tensor = torch.tensor(8, dtype=torch.int32)
    if parameter:
        window.register_parameter("auto_window", torch.nn.Parameter(tensor, requires_grad=False))
    else:
        window.register_buffer("auto_window", tensor)
    model = torch.nn.Module()
    model.network = torch.nn.Module()
    model.network.fixed_encoder = torch.nn.Module()
    model.network.fixed_encoder.change_detector = torch.nn.Sequential(
        torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity(), window)
    model.other_weight = torch.nn.Parameter(torch.ones(2))
    return model


def _dml_window_state(model):
    state = native_state(model)
    architecture = {"name": "dmlcdnet", "in_channels": 13}
    state["architecture"] = architecture
    state["config"]["model"] = copy.deepcopy(architecture)
    state["signature"]["architecture"] = copy.deepcopy(architecture)
    state["model_state"][WINDOW_KEY] = torch.tensor(4, dtype=torch.int64)
    return state


def test_declared_dml_window_restores_exact_dtype_then_native_roundtrip(tmp_path):
    model = _dml_window_model()
    state = _dml_window_state(model)
    path = tmp_path / "dynamic-window.pt"
    checkpoint.save_native_checkpoint(path, state)
    loaded = checkpoint.load_checkpoint(path)
    checkpoint.load_model_weights(model, loaded)
    assert model.state_dict()[WINDOW_KEY].dtype == torch.int64
    assert model.state_dict()[WINDOW_KEY].item() == 4
    assert loaded["_checkpoint_restored_runtime_buffers"][0]["key"] == WINDOW_KEY
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in loaded["model_state"].items())


@pytest.mark.parametrize("defect", ("wrong_architecture", "parameter", "float_source", "bad_value",
                                    "bad_shape", "other_weight"))
def test_dml_window_exception_does_not_weaken_other_identity_checks(defect):
    model = _dml_window_model(parameter=defect == "parameter")
    state = _dml_window_state(model)
    if defect == "wrong_architecture":
        state["architecture"] = {"name": "sage_cd", "in_channels": 13}
    elif defect == "float_source":
        state["model_state"][WINDOW_KEY] = torch.tensor(4., dtype=torch.float32)
    elif defect == "bad_value":
        state["model_state"][WINDOW_KEY] = torch.tensor(0, dtype=torch.int64)
    elif defect == "bad_shape":
        state["model_state"][WINDOW_KEY] = torch.tensor([4], dtype=torch.int64)
    elif defect == "other_weight":
        state["model_state"]["other_weight"] = state["model_state"]["other_weight"].double()
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="tensor identity differs"):
        checkpoint.load_model_weights(model, state)
    assert all(torch.equal(value, model.state_dict()[key]) and value.dtype == model.state_dict()[key].dtype
               for key, value in before.items())
