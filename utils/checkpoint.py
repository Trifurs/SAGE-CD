"""Strict, self-contained checkpoint IO for the final SAGE-CD release.

The 95 final frozen legacy files contain NumPy RNG objects and need Python
pickle. Only a byte-for-byte match in the shipped, trusted release manifest
enables that reader. The main five are local; the others may be external files.
Unknown files are *only* read with ``weights_only=True``. Never generate or
accept a manifest for an untrusted downloaded checkpoint.

Legacy checkpoints are inference / weights-initialization artifacts. Their old
pipeline signature is verified against the release manifest, not replaced with
the new implementation identity, and they cannot silently resume training.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from collections.abc import Mapping

import numpy as np
import torch
from utils.paths import DEFAULT_TRUST_MANIFEST

NATIVE_FORMAT = "sage_cd_native_v1"
MANIFEST_KIND = "sage_cd_weights_manifest_v1"
DEFAULT_MANIFEST = DEFAULT_TRUST_MANIFEST
ARCHITECTURE_ALIASES = {
    "terrain_graph_local_rbf": "sage_cd",
    "terrain_local_rbf_delete_jdr": "sage_cd_delete_jdr",
    "terrain_local_rbf_delete_oagi": "sage_cd_delete_oagi",
    "terrain_local_rbf_delete_lrbp": "sage_cd_delete_lrbp",
}
COMPARISON_ARCHITECTURES = frozenset((
    "fc_ef", "fc_siam_conc", "fc_siam_diff", "snunet_cd", "bit", "ussfcnet",
    "cfnet", "changevit", "smow_net", "dmlcdnet", "cdmamba",
))
SUPPORTED_ARCHITECTURES = frozenset(ARCHITECTURE_ALIASES.values()) | COMPARISON_ARCHITECTURES


def canonical_architecture(architecture):
    """Map an audited historical config name to its exact final architecture.

    This never edits a legacy checkpoint's config/signature/hash. All aliases
    have identical model tensors and forward operations to their final name.
    """
    if not isinstance(architecture, dict):
        raise ValueError("Architecture must be a dictionary")
    result = copy.deepcopy(architecture)
    result["name"] = ARCHITECTURE_ALIASES.get(result.get("name"), result.get("name"))
    channels = (12, 13) if result.get("name") in COMPARISON_ARCHITECTURES else (13,)
    if (result.get("name") not in SUPPORTED_ARCHITECTURES or
            type(result.get("in_channels")) is not int or result["in_channels"] not in channels):
        raise ValueError("Checkpoint architecture is outside this final release")
    if 'study_options' in result:
        if result['name'] != 'sage_cd':
            raise ValueError('study_options are supported only for sage_cd')
        from models.sage_cd import canonical_study_options
        options = canonical_study_options(result['study_options'])
        if options:
            result['study_options'] = options
        else:
            result.pop('study_options')
    return result


def stable_hash(value):
    """Use the original v5 JSON convention so its recorded hashes still verify."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False).encode("utf-8")).hexdigest()


def sha256_file(path):
    with Path(path).expanduser().open("rb") as stream:
        return _stream_hash(stream)


def _stream_hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def tensor_metadata(model_state):
    if not isinstance(model_state, Mapping) or not model_state:
        raise ValueError("Checkpoint must contain a nonempty model_state mapping")
    result = {}
    for name, value in model_state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Every model_state item must be a named tensor")
        if value.layout != torch.strided:
            raise ValueError("Unsupported non-strided checkpoint tensor")
        result[name] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    return result


def _validate_common(state):
    if not isinstance(state, dict):
        raise ValueError("Checkpoint root must be a dictionary")
    for name in ("config", "architecture", "signature", "execution"):
        if not isinstance(state.get(name), dict):
            raise ValueError("Checkpoint missing dictionary: " + name)
    architecture = state["architecture"]
    if (architecture != state["config"].get("model") or
            architecture != state["signature"].get("architecture")):
        raise ValueError("Checkpoint config/signature architecture disagree")
    canonical_architecture(architecture)
    if type(state.get("epoch")) is not int or state["epoch"] < 1:
        raise ValueError("Checkpoint epoch must be a positive integer")
    if state.get("threshold") != .5 or state.get("selection_split") != "val":
        raise ValueError("Checkpoint must use validation selection and fixed threshold 0.5")
    if state.get("config_hash") != stable_hash(state["config"]):
        raise ValueError("Checkpoint config_hash disagrees with its recorded config")
    tensor_metadata(state.get("model_state"))
    execution = state["execution"]
    if (type(execution.get("amp_enabled")) is not bool or
            type(execution.get("grad_scaler_enabled")) is not bool or
            execution.get("amp_dtype") not in ("float32", "float16", "bfloat16")):
        raise ValueError("Checkpoint execution must record its effective AMP identity")
    if (execution["amp_enabled"] != (execution["amp_dtype"] != "float32") or
            execution["grad_scaler_enabled"] != (execution["amp_dtype"] == "float16") or
            bool(state.get("scaler_state")) != execution["grad_scaler_enabled"]):
        raise ValueError("Checkpoint scaler and execution precision disagree")


def _validate_legacy(state):
    _validate_common(state)
    if (state["architecture"].get("in_channels") != 13 or
            state["config"].get("data", {}).get("susceptibility_exposure") not in
            ("observed", "neutral", "shuffled")):
        raise ValueError("Trusted legacy release weights must use the final 13-slot exposure protocol")
    if state.get("checkpoint_version") != 5:
        raise ValueError("Trusted legacy checkpoint must have original version 5")
    signature = state["signature"]
    required = ("implementation", "pipeline_implementation", "training_implementation",
                "backend", "data_identity", "training", "objective", "rows")
    if any(not isinstance(signature.get(key), dict) or not signature[key] for key in required):
        raise ValueError("Legacy checkpoint lacks its original complete pipeline signature")
    if signature["objective"] != state["config"].get("loss"):
        raise ValueError("Legacy objective and config disagree")
    if state.get("incomplete_smoke") is not False or state.get("max_batches") is not None:
        raise ValueError("The release only accepts completed formal legacy fits")
    selection = state.get("selection_run", {})
    if (selection.get("status") != "complete" or
            selection.get("best_epoch") != state["epoch"] or
            state.get("best_epoch") != state["epoch"] or
            type(selection.get("completed_epoch")) is not int or
            type(selection.get("epochs_budget")) is not int or
            not state["epoch"] <= selection["completed_epoch"] <= selection["epochs_budget"] or
            selection.get("best_val_unique_iou") != state.get("best_val_unique_iou")):
        raise ValueError("Legacy file is not the completed validation-selected best checkpoint")
    history = state.get("history")
    if not isinstance(history, list) or len(history) != state["epoch"]:
        raise ValueError("Legacy checkpoint history does not reach its selected weight epoch")
    if any(row.get("epoch") != i for i, row in enumerate(history, 1)):
        raise ValueError("Legacy checkpoint history must have contiguous epochs")
    last = history[-1].get("validation", {}).get("unique_pixel", {}).get("iou")
    if last != state.get("best_val_unique_iou"):
        raise ValueError("Legacy selected validation IoU disagrees with checkpoint history")


def _manifest_entry(state, sha256, *, source_record=None):
    _validate_legacy(state)
    metadata = tensor_metadata(state["model_state"])
    result = {
        "format": "legacy_v5", "sha256": sha256, "checkpoint_version": 5,
        "architecture": copy.deepcopy(state["architecture"]),
        "config": copy.deepcopy(state["config"]),
        "config_digest": stable_hash(state["config"]),
        "signature_digest": stable_hash(state["signature"]),
        "tensor_metadata": metadata, "tensor_metadata_digest": stable_hash(metadata),
        "execution_digest": stable_hash(state["execution"]),
        "selection_digest": stable_hash(state["selection_run"]),
        "selected_epoch": state["epoch"],
        "seed": state["config"]["training"]["seed"],
        "normalization": state["config"]["data"].get("normalization", "per_patch_minmax"),
    }
    if source_record is not None:
        if source_record.get("checkpoint_sha256") != sha256:
            raise ValueError("Source evidence does not bind this checkpoint SHA256")
        bindings = {"model": state["architecture"]["name"],
                    "seed": state["config"]["training"]["seed"],
                    "selected_epoch": state["epoch"],
                    "exposure": state["config"]["data"]["susceptibility_exposure"]}
        if any(key in source_record and source_record[key] != value
               for key, value in bindings.items()):
            raise ValueError("Frozen source record disagrees with checkpoint architecture/seed/selection/exposure")
        result["source_record"] = copy.deepcopy(source_record)
    return result


def make_legacy_manifest_entry(path, expected_sha256, *, source_record=None):
    """Release-builder only: register a previously audited original v5 file.

    ``expected_sha256`` must come from a trusted frozen assessment, never from an
    untrusted download next to the file. This intentionally is not a CLI escape
    hatch for loading arbitrary pickles.
    """
    if not _valid_sha(expected_sha256):
        raise ValueError("Expected an independently verified SHA256")
    with Path(path).expanduser().open("rb") as stream:
        actual = _stream_hash(stream)
        if actual != expected_sha256:
            raise ValueError("Legacy checkpoint SHA256 differs from frozen source evidence")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=False)
        stream.seek(0)
        if _stream_hash(stream) != actual:
            raise ValueError("Checkpoint changed while being registered")
    return _manifest_entry(state, actual, source_record=source_record)


def _valid_sha(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def _read_manifest(manifest):
    if manifest is None:
        manifest = DEFAULT_MANIFEST
        if not manifest.exists():
            return {}
    value = (copy.deepcopy(manifest) if isinstance(manifest, Mapping) else
             json.loads(Path(manifest).expanduser().read_text(encoding="utf-8")))
    if (value.get("schema_version") != 1 or value.get("kind") != MANIFEST_KIND or
            not isinstance(value.get("checkpoints"), list)):
        raise ValueError("Invalid trusted weights manifest schema")
    entries = {}
    for entry in value["checkpoints"]:
        if (not isinstance(entry, dict) or not _valid_sha(entry.get("sha256")) or
                entry["sha256"] in entries or entry.get("format") != "legacy_v5"):
            raise ValueError("Invalid or duplicate trusted checkpoint manifest entry")
        entries[entry["sha256"]] = entry
    return entries


def _verify_manifest_state(state, entry, checksum):
    expected = _manifest_entry(state, checksum, source_record=entry.get("source_record"))
    if any(entry.get(key) != value for key, value in expected.items()):
        raise ValueError("Legacy checkpoint no longer matches its trusted manifest identity")


def _validate_native(state):
    _validate_common(state)
    if canonical_architecture(state["architecture"]) != state["architecture"]:
        raise ValueError("Native checkpoints must use final canonical architecture names")
    if state.get("checkpoint_format") != NATIVE_FORMAT or state.get("checkpoint_version") != 1:
        raise ValueError("Unknown native checkpoint format/version")
    if (state.get("config_digest") != stable_hash(state["config"]) or
            state.get("signature_digest") != stable_hash(state["signature"])):
        raise ValueError("Native checkpoint config/signature digest mismatch")
    _assert_safe(state)


def load_checkpoint(path, device="cpu", *, trust_manifest=None, for_resume=False):
    """Read native safe checkpoints or an exact registered original v5 file.

    Return the original state plus private ``_checkpoint_*`` provenance keys.
    File location/name is irrelevant: an external copy of the original best.pt
    works when its bytes match the trusted release manifest.
    """
    entries = _read_manifest(trust_manifest)
    location = Path(path).expanduser()
    if not location.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {location}. Supply --checkpoint or SAGE_CD_CHECKPOINT; pretrained weights are not bundled with the source checkout.')
    with location.open("rb") as stream:
        checksum = _stream_hash(stream)
        entry = entries.get(checksum)
        if entry is not None and for_resume:
            raise ValueError("Legacy v5 supports weights-only initialization/evaluation; training resume requires a native checkpoint")
        stream.seek(0)
        if entry is not None:
            state = torch.load(stream, map_location=device, weights_only=False)
            _verify_manifest_state(state, entry, checksum)
            format_name = "legacy_v5"
        else:
            try:
                state = torch.load(stream, map_location=device, weights_only=True)
            except Exception as exc:
                raise ValueError("Unregistered checkpoint was rejected by the safe reader; use an audited release weight with its trusted manifest (SAGE_CD_TRUST_MANIFEST), or a native checkpoint") from exc
            _validate_native(state)
            format_name = NATIVE_FORMAT
        stream.seek(0)
        if _stream_hash(stream) != checksum:
            raise ValueError("Checkpoint changed while being read")
    state["_checkpoint_format"] = format_name
    state["_checkpoint_sha256"] = checksum
    if for_resume:
        validate_resume_checkpoint(state)
    return state


def load_model_weights(model, checkpoint):
    """Always load strictly; never drop/rename keys or silently cast dtypes."""
    actual = tensor_metadata(checkpoint.get("model_state"))
    expected = tensor_metadata(model.state_dict())
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        changed = sorted(key for key in actual.keys() & expected.keys()
                         if actual[key] != expected[key])
        # The authors initialize this observational registered buffer as int32,
        # then replace it with torch.tensor(window_size) (int64) in forward.
        # Restore that exact recorded buffer before strict loading; do not cast
        # the checkpoint into the constructor dtype, and never exempt a weight.
        window_key = "network.fixed_encoder.change_detector.3.auto_window"
        can_restore = (not missing and not extra and changed == [window_key] and
                       canonical_architecture(checkpoint["architecture"])["name"] == "dmlcdnet")
        if can_restore:
            parent_name, buffer_name = window_key.rsplit(".", 1)
            try:
                parent = model.get_submodule(parent_name)
            except (AttributeError, KeyError):
                can_restore = False
            else:
                recorded = checkpoint["model_state"][window_key]
                existing = parent._buffers.get(buffer_name)
                integer_types = (torch.int32, torch.int64)
                can_restore = (buffer_name not in parent._parameters and
                               isinstance(existing, torch.Tensor) and
                               recorded.ndim == existing.ndim == 0 and
                               recorded.dtype in integer_types and existing.dtype in integer_types and
                               1 <= int(recorded.item()) <= 16 and 1 <= int(existing.item()) <= 16)
        if not can_restore:
            raise ValueError(f"Checkpoint/model tensor identity differs (missing={missing}, extra={extra}, changed={changed})")
        restoration = dict(key=window_key, constructor_dtype=str(existing.dtype),
                           checkpoint_dtype=str(recorded.dtype), recorded_value=int(recorded.item()),
                           reason="Author forward replaces its registered integer window buffer")
        parent._buffers[buffer_name] = recorded.detach().to(device=existing.device).clone()
        checkpoint.setdefault("_checkpoint_restored_runtime_buffers", []).append(restoration)
        expected = tensor_metadata(model.state_dict())
        if actual != expected:
            raise ValueError("Declared runtime-buffer restoration did not produce exact tensor identity")
    channels = getattr(model, "in_channels", None)
    if channels is not None and channels != checkpoint["architecture"]["in_channels"]:
        raise ValueError("Checkpoint/model input channel count differs")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model


def _assert_safe(value, trail="checkpoint"):
    if value is None or type(value) in (str, bool, int, bytes):
        return
    if type(value) is float:
        if not math.isfinite(value):
            # PyTorch ReduceLROnPlateau intentionally stores +/-inf sentinels:
            # mode_worse always, and best before warmup reaches its first score.
            scheduler_sentinel = (trail.startswith("checkpoint.scheduler_state.") and
                                  trail.rsplit(".", 1)[-1] in ("mode_worse", "best") and
                                  math.isinf(value))
            if not scheduler_sentinel:
                raise ValueError("Non-finite value in " + trail)
        return
    if isinstance(value, torch.Tensor):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if type(key) not in (str, int, float, bool):
                raise ValueError("Unsafe dictionary key in " + trail)
            _assert_safe(item, trail + "." + str(key))
        return
    if type(value) in (list, tuple):
        for item in value:
            _assert_safe(item, trail)
        return
    raise ValueError("Unsafe native checkpoint object in " + trail + ": " + type(value).__name__ + "; encode NumPy RNG with capture_rng()")


def save_native_checkpoint(path, state):
    """Atomically save a safe new-engine state without editing legacy files."""
    payload = {key: value for key, value in state.items() if not key.startswith("_checkpoint_")}
    payload["checkpoint_format"] = NATIVE_FORMAT
    payload["checkpoint_version"] = 1
    payload.setdefault("architecture", copy.deepcopy(payload["config"]["model"]))
    payload["signature"] = copy.deepcopy(payload["signature"])
    payload["signature"].setdefault("architecture", copy.deepcopy(payload["architecture"]))
    payload["config_hash"] = stable_hash(payload["config"])
    payload["config_digest"] = stable_hash(payload["config"])
    payload["signature_digest"] = stable_hash(payload["signature"])
    payload.setdefault("threshold", .5)
    payload.setdefault("selection_split", "val")
    _validate_native(payload)
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=destination.name + ".", suffix=".tmp",
                                         dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_resume_checkpoint(state, expected_identity=None, *, execution=None):
    """Require native full-state resume and, when given, an exact new signature.

    The caller must construct ``expected_identity`` from its current model,
    loss/training settings, verified data/splits, runtime and implementation.
    Cross-engine legacy optimizers never satisfy this contract.
    """
    _validate_native(state)
    if state.get("_checkpoint_format", NATIVE_FORMAT) != NATIVE_FORMAT:
        raise ValueError("Legacy checkpoint cannot resume native training")
    for key in ("optimizer_state", "scheduler_state", "scaler_state", "rng_state",
                "validation_generator", "history", "best_epoch", "best_val_unique_iou",
                "stale_epochs", "selection_run"):
        if key not in state:
            raise ValueError("Native resume missing state: " + key)
    if not isinstance(state["optimizer_state"], dict) or not state["optimizer_state"]:
        raise ValueError("Native resume requires optimizer state")
    if not isinstance(state["scheduler_state"], dict) or not state["scheduler_state"]:
        raise ValueError("Native resume requires scheduler state")
    history = state["history"]
    if (not isinstance(history, list) or len(history) != state["epoch"] or
            any(row.get("epoch") != i for i, row in enumerate(history, 1))):
        raise ValueError("Native resume requires complete contiguous epoch history")
    if expected_identity is not None and state["signature"] != expected_identity:
        raise ValueError("Native resume identity differs; start a separate run for changed data, model, training or implementation")
    if execution is not None and state["execution"] != execution:
        raise ValueError("Native resume execution/precision/device differs")
    _validate_rng(state["rng_state"])
    if not isinstance(state["validation_generator"], torch.Tensor):
        raise ValueError("Native resume requires validation generator RNG")
    return state


def capture_rng(generator=None, validation_generator=None):
    """Capture RNG using only tensors and primitive values (safe torch.load)."""
    numpy = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": {"bit_generator": numpy[0], "state": numpy[1].tolist(),
                  "position": int(numpy[2]), "has_gauss": int(numpy[3]),
                  "cached_gaussian": float(numpy[4])},
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator": generator.get_state() if generator is not None else None,
    }
    if validation_generator is not None:
        state["validation_generator"] = validation_generator.get_state()
    return state


def _validate_rng(state):
    if not isinstance(state, dict) or not isinstance(state.get("numpy"), dict):
        raise ValueError("Native RNG state must use safe NumPy encoding")
    numpy = state["numpy"]
    if (numpy.get("bit_generator") != "MT19937" or
            not isinstance(numpy.get("state"), list) or len(numpy["state"]) != 624 or
            any(type(value) is not int or not 0 <= value <= 2**32 - 1 for value in numpy["state"]) or
            type(numpy.get("position")) is not int or not 0 <= numpy["position"] <= 624 or
            numpy.get("has_gauss") not in (0, 1) or
            type(numpy.get("cached_gaussian")) not in (int, float) or
            not math.isfinite(numpy["cached_gaussian"])):
        raise ValueError("Malformed native NumPy RNG state")
    probe = random.Random()
    try:
        probe.setstate(state["python"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed native Python RNG state") from exc
    for key in ("torch", "loader_generator", "validation_generator"):
        value = state.get(key)
        if (key == "torch" or value is not None) and (
                not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1):
            raise ValueError("Malformed native RNG tensor: " + key)
    cuda = state.get("cuda")
    if cuda is not None and (not isinstance(cuda, list) or
                            any(not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or
                                value.ndim != 1 for value in cuda)):
        raise ValueError("Malformed native CUDA RNG state")


def restore_rng(state, generator=None, validation_generator=None):
    """Restore a previously captured native RNG state; device count must match."""
    _validate_rng(state)
    cuda = state.get("cuda")
    if cuda is not None and (not torch.cuda.is_available() or len(cuda) != torch.cuda.device_count()):
        raise ValueError("Exact resume requires the original CUDA device count")
    if generator is not None and state.get("loader_generator") is None:
        raise ValueError("Checkpoint lacks training loader generator RNG")
    if validation_generator is not None and state.get("validation_generator") is None:
        raise ValueError("Checkpoint lacks validation loader generator RNG")
    numpy = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((numpy["bit_generator"], np.asarray(numpy["state"], dtype=np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if cuda is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda])
    if generator is not None:
        generator.set_state(state["loader_generator"].cpu())
    if validation_generator is not None:
        validation_generator.set_state(state["validation_generator"].cpu())
