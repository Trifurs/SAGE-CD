"""Input validation shared by the published comparison adapters."""
from __future__ import annotations
import torch


def validate_channels(in_channels: int) -> None:
    if type(in_channels) is not int or in_channels not in (12, 13):
        raise ValueError("in_channels must be 12 (two 6-band images) or 13 (+ susceptibility)")


def validate_input(x: torch.Tensor, in_channels: int) -> None:
    if x.ndim != 4 or x.shape[1] != in_channels:
        raise ValueError(f"Expected [B, {in_channels}, H, W], got {tuple(x.shape)}")
    if min(x.shape[0], x.shape[2], x.shape[3]) < 1:
        raise ValueError("Batch and spatial dimensions must be positive")

