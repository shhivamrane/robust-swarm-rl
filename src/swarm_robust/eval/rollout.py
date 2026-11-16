"""Run a trained policy for a number of episodes and collect per-episode metrics.

``obs_perturbation`` is installed on the env (physical-space attacks, from M4).
``policy_perturb`` is applied to normalised obs inside the loop (l_inf attacks that need
the policy, e.g. PGD). Eval seeds are offset by ``EVAL_SEED_OFFSET`` so they never
coincide with training seeds.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from swarm_robust.algos.ppo import Agent
from swarm_robust.envs.base import ObsPerturbation
from swarm_robust.envs.vec import EnvSpec, EpisodeTracker
from swarm_robust.utils.normalizer import ObsNormalizer

EVAL_SEED_OFFSET = 1_000_000


def evaluate(
    agent: Agent,
    normalizer: ObsNormalizer,
    spec: EnvSpec,
    episodes: int,
    seed: int,
    deterministic: bool = True,
    obs_perturbation: ObsPerturbation | None = None,
    policy_perturb: Callable[[torch.Tensor, dict[str, Any]], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Returns ``{"mean": {metric: value}, "episodes": [per-episode dicts]}``."""
    env = spec.make()
    if obs_perturbation is not None:
        env.obs_perturbation = obs_perturbation
    rows = []
    try:
        for ep in range(episodes):
            tracker = EpisodeTracker(spec.success_tol)
            obs, info = env.reset(seed=EVAL_SEED_OFFSET + seed * 1000 + ep)
            done = False
            while not done:
                z = torch.as_tensor(normalizer.normalize(obs)).unsqueeze(0)
                if policy_perturb is not None:
                    z = policy_perturb(z, info).detach()
                with torch.no_grad():
                    a, _, _ = agent.act(z, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(a.squeeze(0).numpy())
                tracker.step(r, info)
                done = term or trunc
            rows.append({"episode": ep, **tracker.summary(info)})
    finally:
        env.close()
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "episode"}
    return {"mean": mean, "episodes": rows}
