"""Fallback testbed: MPE ``simple_spread`` behind the same interface as the drone env.

Uses the Farama ``mpe2`` package (MPE moved out of PettingZoo in 1.25), CPU-only NumPy,
no JAX. N agents must cover N landmarks without colliding.

Observation row for agent ``i`` (2-D world, upstream order, ``N`` agents):

==============================  ============  =======================================
columns                         name          meaning
==============================  ============  =======================================
``[0:2]``                       own_vel       own velocity
``[2:4]``                       own_pos       own absolute position  <- GPS attacks
``[4 : 4+2N]``                  landmark_rel  landmark positions relative to own TRUE pos
``[4+2N+2k : 6+2N+2k]``         neighbour_k   k-th other agent, RELATIVE to own true pos
``[4+2N+2(N-1) : ...]``         comm          communication channels (all zero here)
==============================  ============  =======================================

Known limitation: MPE computes the relative slices from the true position, so a GPS
attack that only edits ``own_pos`` does not shift ``landmark_rel``. Attacks that want a
physically consistent spoof on MPE must also shift ``landmark_rel`` (by ``-offset``) and
``neighbour_k`` (by ``-offset``). This is documented in docs/obs_layout.md.

Actions: our interface is ``[-1, 1]^5`` per agent, mapped linearly to MPE's ``[0, 1]^5``
(no-op, left, right, down, up). Team reward is the mean of the per-agent rewards.
MPE never terminates early; episodes are truncated after ``max_cycles`` steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from swarm_robust.envs.base import ObsLayout, ObsPerturbation, identity_perturbation


@dataclass
class MPEEnvConfig:
    n_agents: int = 3
    local_ratio: float = 0.5
    max_cycles: int = 25
    cover_tol: float = 0.1  # landmark counts as covered if an agent is within this distance


def make_mpe_layout(n_agents: int) -> ObsLayout:
    lm = 4 + 2 * n_agents
    nb = tuple(slice(lm + 2 * k, lm + 2 * k + 2) for k in range(n_agents - 1))
    comm_start = lm + 2 * (n_agents - 1)
    obs_dim = comm_start + 2 * (n_agents - 1)
    return ObsLayout(
        obs_dim=obs_dim,
        own_pos=slice(2, 4),
        own_vel=slice(0, 2),
        neighbour_pos=nb,
        neighbour_pos_frame="relative",
        pos_dim=2,
        extra={"landmark_rel": slice(4, lm), "comm": slice(comm_start, obs_dim)},
    )


class MPESwarmEnv(gym.Env):
    """MPE simple_spread with the :class:`swarm_robust.envs.base.SwarmEnv` contract."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        cfg: MPEEnvConfig | None = None,
        obs_perturbation: ObsPerturbation | None = None,
    ) -> None:
        from mpe2 import simple_spread_v3

        self.cfg = cfg or MPEEnvConfig()
        self._env = simple_spread_v3.parallel_env(
            N=self.cfg.n_agents,
            local_ratio=self.cfg.local_ratio,
            max_cycles=self.cfg.max_cycles,
            continuous_actions=True,
        )
        self.agents = list(self._env.possible_agents)
        self.n_agents = self.cfg.n_agents
        self.layout = make_mpe_layout(self.n_agents)
        self.obs_dim = self.layout.obs_dim
        self.act_dim = int(self._env.action_space(self.agents[0]).shape[0])
        self.obs_perturbation = obs_perturbation or identity_perturbation
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.n_agents, self.obs_dim), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(self.n_agents, self.act_dim), dtype=np.float32
        )
        self.t = 0

    # ----------------------------------------------------------------- helpers
    @property
    def _world(self) -> Any:
        return self._env.unwrapped.world

    def _stack(self, per_agent: dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([per_agent[a] for a in self.agents]).astype(np.float32)

    def _info(self, true_obs: np.ndarray) -> dict[str, Any]:
        pos = np.array([a.state.p_pos for a in self._world.agents])
        lms = np.array([lm.state.p_pos for lm in self._world.landmarks])
        d = np.linalg.norm(lms[:, None, :] - pos[None, :, :], axis=-1)  # (landmarks, agents)
        cover = d.min(axis=1)
        pair = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
        sizes = np.array([a.size for a in self._world.agents])
        touching = pair < (sizes[:, None] + sizes[None, :])
        np.fill_diagonal(touching, False)
        return {
            "t": self.t,
            "dt": float(self._world.dt),
            "true_obs": true_obs,
            "true_pos": pos,
            "true_vel": np.array([a.state.p_vel for a in self._world.agents]),
            "target_pos": lms,
            "pos_error": cover,
            "covered": bool((cover < self.cfg.cover_tol).all()),
            "n_collisions": int(touching.sum() // 2),
            "min_pair_dist": float(pair[np.triu_indices(len(pos), k=1)].min()) if len(pos) > 1 else float("inf"),
            "collision": bool(touching.any()),
            "crashed": False,
        }

    def _emit(self, raw_obs: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, Any]]:
        true_obs = self._stack(raw_obs)
        info = self._info(true_obs)
        obs = self.obs_perturbation(true_obs.copy(), info, self.t)
        return np.asarray(obs, dtype=np.float32), info

    # ----------------------------------------------------------------- gym API
    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        raw, _ = self._env.reset(seed=seed)
        self.t = 0
        return self._emit(raw)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0).reshape(self.n_agents, -1)
        a = (a + 1.0) / 2.0
        raw, rewards, terms, truncs, _ = self._env.step({ag: a[i] for i, ag in enumerate(self.agents)})
        self.t += 1
        terminated = bool(any(terms.values()))
        truncated = bool(any(truncs.values())) or not raw
        if not raw:  # episode over: PettingZoo returns empty dicts; keep last obs shape
            raw = {ag: np.zeros(self.obs_dim, dtype=np.float32) for ag in self.agents}
        obs, info = self._emit(raw)
        reward = float(np.mean([rewards.get(ag, 0.0) for ag in self.agents]))
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._env.close()
