"""Minimal vectorised swarm envs for PPO rollouts.

Why not ``gymnasium.vector``: it merges every info dict every step (slow with our array
infos, see docs/benchmark_local.md) and its default next-step autoreset hides the final
observation that truncation bootstrapping needs. These classes return exactly what PPO
needs and nothing else.

``step(actions)`` returns ``(obs, rewards, terminated, truncated, final_obs, episodes)``:
* ``obs``: (E, N, D) raw physical observations; already the reset obs for envs that finished
* ``final_obs``: (E, N, D) last obs of the finished episode (equal to ``obs`` otherwise)
* ``episodes``: list of stat dicts for episodes that finished this step

Envs are described by picklable ``EnvSpec`` tuples so they can be rebuilt in subprocesses
(Windows uses ``spawn``).
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from swarm_robust.envs import make_env


@dataclass(frozen=True)
class EnvSpec:
    name: str
    n_agents: int
    kwargs: dict[str, Any] = field(default_factory=dict)
    success_tol: float = 0.1  # m; success = no crash and every pos_error below this at the end
    obs_aug: dict[str, Any] | None = None  # training-time physical augmentation (defences.ramp_aug)

    def make(self):
        env = make_env(self.name, n_agents=self.n_agents, **self.kwargs)
        if self.obs_aug:
            from swarm_robust.defences.ramp_aug import build_obs_aug  # lazy: avoids an import cycle

            env.obs_perturbation = build_obs_aug(self.obs_aug, env.n_agents, env.layout)
        return env

    def without_aug(self) -> EnvSpec:
        """The same env without training augmentation (for evaluation)."""
        return replace(self, obs_aug=None)


def seeded_reset(env, seed: int):
    """Reset with a seed, re-seeding a seedable obs hook (ramp_aug) first."""
    hook_seed = getattr(env.obs_perturbation, "seed", None)
    if callable(hook_seed):
        hook_seed(seed)
    return env.reset(seed=seed)


class EpisodeTracker:
    """Accumulates per-episode statistics inside one env."""

    def __init__(self, success_tol: float) -> None:
        self.tol = success_tol
        self.reset()

    def reset(self) -> None:
        self.ret, self.len, self.min_pair = 0.0, 0, float("inf")

    def step(self, reward: float, info: dict[str, Any]) -> None:
        self.ret += reward
        self.len += 1
        self.min_pair = min(self.min_pair, float(info.get("min_pair_dist", np.inf)))

    def summary(self, info: dict[str, Any]) -> dict[str, float]:
        err = np.asarray(info["pos_error"], float)
        crashed = bool(info.get("crashed", False))
        return {
            "return": self.ret,
            "length": self.len,
            "crashed": float(crashed),
            "success": float((not crashed) and bool((err < self.tol).all())),
            "pos_error": float(err.mean()),
            "min_pair_dist": self.min_pair,
            "collision": float(bool(info.get("collision", False))),
        }


def _step_one(env, tracker: EpisodeTracker, action: np.ndarray):
    obs, r, term, trunc, info = env.step(action)
    tracker.step(r, info)
    final, ep = obs, None
    if term or trunc:
        ep = tracker.summary(info)
        tracker.reset()
        obs, _ = env.reset()
    return obs, r, term, trunc, final, ep


class SyncVecEnv:
    """All envs in this process. Best for num_envs == 1, tests, and debugging."""

    def __init__(self, spec: EnvSpec, num_envs: int) -> None:
        self.spec = spec
        self.envs = [spec.make() for _ in range(num_envs)]
        self.trackers = [EpisodeTracker(spec.success_tol) for _ in range(num_envs)]
        e = self.envs[0]
        self.num_envs, self.n_agents, self.obs_dim, self.act_dim = num_envs, e.n_agents, e.obs_dim, e.act_dim
        self.layout = e.layout

    def reset(self, seed: int) -> np.ndarray:
        for t in self.trackers:
            t.reset()
        return np.stack([seeded_reset(env, seed + i)[0] for i, env in enumerate(self.envs)])

    def step(self, actions: np.ndarray):
        out = [_step_one(env, tr, a) for env, tr, a in zip(self.envs, self.trackers, actions, strict=True)]
        return _collate(out)

    def close(self) -> None:
        for env in self.envs:
            env.close()


def _worker(remote, spec: EnvSpec) -> None:
    env, tracker = spec.make(), EpisodeTracker(spec.success_tol)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(_step_one(env, tracker, data))
            elif cmd == "reset":
                tracker.reset()
                remote.send(seeded_reset(env, data)[0])
            elif cmd == "close":
                break
    finally:
        env.close()
        remote.close()


class SubprocVecEnv:
    """One subprocess per env. Use num_envs ~= number of CPU cores (4 on Kaggle)."""

    def __init__(self, spec: EnvSpec, num_envs: int) -> None:
        self.spec = spec
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for _ in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, spec), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        probe = spec.make()  # cheap way to read the dimensions without a round-trip protocol
        self.num_envs, self.n_agents, self.obs_dim, self.act_dim = num_envs, probe.n_agents, probe.obs_dim, probe.act_dim
        self.layout = probe.layout
        probe.close()

    def reset(self, seed: int) -> np.ndarray:
        for i, r in enumerate(self.remotes):
            r.send(("reset", seed + i))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions: np.ndarray):
        for r, a in zip(self.remotes, actions, strict=True):
            r.send(("step", a))
        return _collate([r.recv() for r in self.remotes])

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


def _collate(out: list) -> tuple:
    obs, r, term, trunc, final, eps = zip(*out, strict=True)
    return (
        np.stack(obs).astype(np.float32),
        np.asarray(r, np.float32),
        np.asarray(term, bool),
        np.asarray(trunc, bool),
        np.stack(final).astype(np.float32),
        [e for e in eps if e is not None],
    )


def make_vec_env(spec: EnvSpec, num_envs: int):
    """Subprocesses when num_envs > 1, otherwise in-process."""
    return SubprocVecEnv(spec, num_envs) if num_envs > 1 else SyncVecEnv(spec, num_envs)
