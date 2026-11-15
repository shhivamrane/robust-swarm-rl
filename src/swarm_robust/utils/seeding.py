"""One call to seed every RNG the project uses."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int, deterministic_torch: bool = False) -> np.random.Generator:
    """Seed Python, NumPy and (if installed) PyTorch; return a fresh NumPy Generator."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
    except ImportError:
        pass
    return np.random.default_rng(seed)
