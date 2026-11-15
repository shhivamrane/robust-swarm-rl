"""Swarm environments sharing one interface (see ``base.py``).

Use :func:`make_env` so training/eval code never imports a simulator directly.
Simulator packages are imported lazily, so MPE-only setups need no PyBullet.
"""

from __future__ import annotations

from typing import Any

from swarm_robust.envs.base import ObsLayout, ObsPerturbation, SwarmEnv, identity_perturbation

__all__ = ["ObsLayout", "ObsPerturbation", "SwarmEnv", "identity_perturbation", "make_env"]


def make_env(name: str, n_agents: int = 2, obs_perturbation: ObsPerturbation | None = None, **kwargs: Any):
    """Create a swarm env. ``name`` is ``"pybullet"`` or ``"mpe"``; extra kwargs go to its config."""
    if name == "pybullet":
        from swarm_robust.envs.swarm_env import PyBulletSwarmEnv, SwarmEnvConfig

        return PyBulletSwarmEnv(SwarmEnvConfig(n_drones=n_agents, **kwargs), obs_perturbation)
    if name == "mpe":
        from swarm_robust.envs.mpe_env import MPEEnvConfig, MPESwarmEnv

        return MPESwarmEnv(MPEEnvConfig(n_agents=n_agents, **kwargs), obs_perturbation)
    raise ValueError(f"unknown env {name!r}; expected 'pybullet' or 'mpe'")
