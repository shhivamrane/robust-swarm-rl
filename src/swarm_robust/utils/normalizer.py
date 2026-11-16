"""Running observation / reward normalisation with save-able state.

Attacks need both views of an observation:
* l_inf attacks (FGSM/PGD) work in NORMALISED space: ``obs_norm = clip((obs - mean) / std)``.
* GPS attacks work in PHYSICAL metres: perturb the raw obs, then call ``normalize``.
``ObsNormalizer`` converts between the two in NumPy and PyTorch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class RunningMeanStd:
    """Parallel-algorithm running mean/variance (as in OpenAI baselines / CleanRL)."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float64).reshape(-1, *self.mean.shape)
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.mean, self.var, self.count = np.array(d["mean"]), np.array(d["var"]), float(d["count"])


class ObsNormalizer:
    """Per-feature normaliser shared by all agents (one network sees every agent's row)."""

    def __init__(self, obs_dim: int, clip: float | None = 10.0, eps: float = 1e-8) -> None:
        self.rms = RunningMeanStd((obs_dim,))
        self.clip = clip
        self.eps = eps
        self.frozen = False

    def update(self, raw: np.ndarray) -> None:
        if not self.frozen:
            self.rms.update(raw)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.rms.var + self.eps)

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        z = (np.asarray(raw, np.float64) - self.rms.mean) / self.std
        if self.clip is not None:
            z = np.clip(z, -self.clip, self.clip)
        return z.astype(np.float32)

    def normalize_t(self, raw: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.rms.mean, dtype=raw.dtype, device=raw.device)
        std = torch.as_tensor(self.std, dtype=raw.dtype, device=raw.device)
        z = (raw - mean) / std
        return z.clamp(-self.clip, self.clip) if self.clip is not None else z

    def denormalize(self, z: np.ndarray) -> np.ndarray:
        """Inverse map (exact only where the clip was inactive)."""
        return (np.asarray(z, np.float64) * self.std + self.rms.mean).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"rms": self.rms.state_dict(), "clip": self.clip, "eps": self.eps}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.rms.load_state_dict(d["rms"])
        self.clip, self.eps = d["clip"], d["eps"]


class RewardScaler:
    """Scale rewards by the running std of the discounted return (gym's NormalizeReward)."""

    def __init__(self, num_envs: int, gamma: float, eps: float = 1e-8) -> None:
        self.rms = RunningMeanStd(())
        self.ret = np.zeros(num_envs)
        self.gamma, self.eps = gamma, eps

    def __call__(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + rewards
        self.rms.update(self.ret)
        self.ret[dones] = 0.0
        return (rewards / np.sqrt(self.rms.var + self.eps)).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"rms": self.rms.state_dict(), "gamma": self.gamma}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.rms.load_state_dict(d["rms"])
        self.gamma = d["gamma"]
