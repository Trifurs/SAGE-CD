"""Small CPU integration: native training resume preserves the next updates.

This uses tiny in-memory inputs and a toy network to exercise the real training
loop, optimizer, scheduler, history, RNG and checkpoint interfaces quickly. It
does not report model quality or replace the full architecture parity tests.
"""
import copy
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from utils import engine
from utils.checkpoint import load_checkpoint, validate_resume_checkpoint
from metrics import BinaryMetrics


class TinyPatches(Dataset):
    def __init__(self, split, augment=False):
        self.split, self.augment, self.epoch = split, augment, 0
        self.rows = [{"id": split + str(i)} for i in range(5)]
        self.in_channels = 13

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(100 + index)
        image = torch.rand(13, 8, 8, generator=generator)
        label = (image[0] > .5).long()
        if self.augment:
            # Verify restoration of all three global generators, in addition
            # to the DataLoader permutation and the network's dropout RNG.
            if random.random() < .5:
                image = image.flip(-1)
                label = label.flip(-1)
            image = image * (.9 + .1 * float(np.random.random()))
            image = image + .01 * torch.rand_like(image)
        return {"image": image, "label": label, "valid": torch.ones_like(label, dtype=torch.bool),
                "id": self.rows[index]["id"]}


def _small_evaluate(model, loader, device, threshold=.5, max_batches=None):
    model.eval()
    counts = BinaryMetrics(threshold)
    count = 0
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            probability = model(batch["image"].to(device)).sigmoid()[:, 0].cpu().numpy()
            counts.update(probability, batch["label"].numpy())
            count += len(batch["id"])
    return {"threshold": threshold, "evaluated_samples": count,
            "complete": count == len(loader.dataset), "unique_pixel": counts.compute()}


@pytest.fixture
def runtime(monkeypatch):
    spec = importlib.util.spec_from_file_location("sage_cd_runtime_train", PROJECT / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "make_dataset", lambda config, split, augment=False:
                        TinyPatches(split, augment))
    monkeypatch.setattr(module, "split_protocol", lambda config: {"name": "synthetic_cpu_test"})
    monkeypatch.setattr(module, "make_model", lambda config, device:
                        torch.nn.Sequential(torch.nn.Conv2d(13, 3, 1), torch.nn.ReLU(),
                                            torch.nn.Dropout2d(.25), torch.nn.Conv2d(3, 1, 1)).to(device))
    monkeypatch.setattr(module, "evaluate", _small_evaluate)
    monkeypatch.setattr(engine, "data_identity", lambda config: {"synthetic_fixture": "fixed"})
    monkeypatch.setattr(engine, "source_identity", lambda: {"synthetic_fixture": "fixed"})
    monkeypatch.setattr(engine, "backend_identity", lambda name: {"torch": str(torch.__version__)})
    return module


def _config(path, output):
    config = {
        "data": {"root": str(path.parent / "unused-data"), "split_dir": None,
                 "normalization": "per_patch_minmax"},
        "model": {"name": "sage_cd", "in_channels": 13},
        "training": {"epochs": 3, "batch_size": 2, "num_workers": 0, "lr": .001,
                     "weight_decay": .0001, "seed": 42, "device": "cpu", "amp": False,
                     "amp_dtype": "float32", "patience": 20, "min_epochs": 1,
                     "min_delta": .0001, "grad_clip": 1.,
                     "scheduler": {"name": "warmup_plateau", "warmup_epochs": 1,
                                   "factor": .5, "patience": 2, "cooldown": 0,
                                   "threshold": .0001, "min_lr": .000001},
                     "performance": {"tf32": False, "cudnn_benchmark": False,
                                     "fused_optimizer": False}},
        "loss": {"name": "bce", "bce_weight": 1., "pos_weight": 1.},
        "output_dir": str(output),
    }
    path.write_text(json.dumps(config), encoding="utf-8")
    return config


def _assert_nested_equal(expected, actual):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            _assert_nested_equal(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            _assert_nested_equal(left, right)
    else:
        assert expected == actual


def test_real_runtime_continuous_vs_native_resume_is_bit_exact(runtime, tmp_path):
    config_path = tmp_path / "config.json"
    _config(config_path, tmp_path / "uninterrupted")
    runtime.main(["--config", str(config_path)])
    reference = load_checkpoint(tmp_path / "uninterrupted" / "last.pt", for_resume=True)
    runtime.main(["--config", str(config_path), "--epochs", "1",
                  "--output-dir", str(tmp_path / "resumed")])
    runtime.main(["--config", str(config_path), "--epochs", "3", "--resume",
                  str(tmp_path / "resumed" / "last.pt"), "--output-dir", str(tmp_path / "resumed")])
    resumed = load_checkpoint(tmp_path / "resumed" / "last.pt", for_resume=True)
    for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state",
                "validation_generator", "best_epoch", "best_val_unique_iou", "stale_epochs",
                "patience_best", "selection_run"):
        _assert_nested_equal(reference[key], resumed[key])
    for left, right in zip(reference["history"], resumed["history"]):
        assert left["epoch"] == right["epoch"]
        assert left["validation"] == right["validation"]
        assert left["train_loss"]["total"] == right["train_loss"]["total"]
        assert left["next_lr"] == right["next_lr"]
    assert resumed["epoch"] == 3
    assert resumed["_checkpoint_format"] == "sage_cd_native_v1"


def test_runtime_resume_rejects_training_change(runtime, tmp_path):
    config_path = tmp_path / "config.json"
    config = _config(config_path, tmp_path / "fit")
    runtime.main(["--config", str(config_path), "--epochs", "1"])
    config["training"]["lr"] = .003
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="resume identity differs"):
        runtime.main(["--config", str(changed), "--resume", str(tmp_path / "fit" / "last.pt"),
                      "--epochs", "2", "--output-dir", str(tmp_path / "changed-fit")])
