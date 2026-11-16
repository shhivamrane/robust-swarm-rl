"""Atomic checkpoints with RNG state, so a run survives Kaggle's 12 h limit.

Resuming restores weights, optimiser, normalisers, counters and RNG states. Env states
are NOT restored: envs are freshly reset on resume. That splits one partial episode per
env and is the usual trade-off for simulators that can't be serialised.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

LATEST = "latest.pt"


def rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def save_checkpoint(ckpt_dir: str | Path, payload: dict[str, Any], tag: str | None = None) -> Path:
    """Write ``latest.pt`` atomically (and ``<tag>.pt`` too if given)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "rng": rng_state()}
    tmp = ckpt_dir / f".{LATEST}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, ckpt_dir / LATEST)
    if tag:
        torch.save(payload, ckpt_dir / f"{tag}.pt")
    return ckpt_dir / LATEST


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / LATEST
    # weights_only=False: the payload holds NumPy arrays and RNG tuples we wrote ourselves.
    return torch.load(path, map_location="cpu", weights_only=False)
