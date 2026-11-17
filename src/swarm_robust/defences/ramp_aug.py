"""Ramp-augmented training (stretch defence): random GPS ramps in the training envs.

Installed as a training env's ``obs_perturbation`` hook (via ``EnvSpec.obs_aug``). At each
episode start (``t == 0``), with probability ``prob``, it samples one attack from the M4
library and applies it for the whole episode:

* 80%: ``gps_ramp`` with rate log-uniform in [0.02, 2] m/s, cap in {0.67, 2, 4} m, profile
  constant/backloaded, direction random/neighbour, targets one/all;
* 20%: ``rigid_shift`` with rate log-uniform in [0.02, 0.2] m/s, cap in {0.67, 2, 4} m.

Onset is uniform in [0.5, 4] s. The ranges are the M4/M6 evaluation ranges, so this tests
the counter-hypothesis "realistic augmentation is all you need" on its own terms
(it trains on the same distribution it is tested on).

Seeding: the vec env calls ``seed(env_seed)`` before each seeded reset; autoresets continue
the same stream, so runs are reproducible.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from swarm_robust.attacks import Attack, make_attack
from swarm_robust.envs.base import ObsLayout

CAPS = (0.67, 2.0, 4.0)


def log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_ramp(rng: np.random.Generator) -> Attack:
    common = {"cap": float(rng.choice(CAPS)), "onset_min_s": 0.5, "onset_max_s": 4.0,
              "profile": str(rng.choice(["constant", "backloaded"]))}
    if rng.random() < 0.8:
        return make_attack("gps_ramp", rate=log_uniform(rng, 0.02, 2.0),
                           direction=str(rng.choice(["random", "neighbour"])),
                           targets=str(rng.choice(["one", "all"])), **common)
    return make_attack("rigid_shift", rate=log_uniform(rng, 0.02, 0.2), **common)


class RampAugmenter:
    """``obs_perturbation`` hook that spoofs a random subset of training episodes."""

    def __init__(self, n_agents: int, layout: ObsLayout, prob: float = 0.5, seed: int = 0) -> None:
        self.n_agents, self.layout, self.prob = n_agents, layout, prob
        self.rng = np.random.default_rng(seed)
        self.attack: Attack | None = None
        self.episodes = self.attacked = 0

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng([seed, 31])

    def __call__(self, obs: np.ndarray, info: dict[str, Any], t: int) -> np.ndarray:
        if t == 0:
            self.episodes += 1
            self.attack = None
            if self.rng.random() < self.prob:
                self.attack = sample_ramp(self.rng)
                self.attack.reset(int(self.rng.integers(2**31)), self.n_agents, self.layout)
                self.attacked += 1
        return obs if self.attack is None else self.attack(obs, info, t)


def build_obs_aug(spec: dict[str, Any], n_agents: int, layout: ObsLayout) -> RampAugmenter:
    kind = spec.get("kind")
    if kind != "ramp_aug":
        raise ValueError(f"unknown obs_aug kind {kind!r}")
    return RampAugmenter(n_agents, layout, prob=float(spec.get("prob", 0.5)))
