"""PyBullet drone-swarm hover env with per-agent observations and an attack hook.

Wraps ``gym_pybullet_drones.envs.MultiHoverAviary`` (learnsyslab/gym-pybullet-drones).
Each of the N drones must fly from its start position to a hover target and hold it.

Observation row for drone ``i`` (physical units, ``N`` drones, see docs/obs_layout.md):

=========================  ===========  ===========================================
columns                    name         meaning
=========================  ===========  ===========================================
``[0:3]``                  own_pos      own GPS position x, y, z (m)  <- GPS attacks
``[3:6]``                  own_rpy      roll, pitch, yaw (rad)
``[6:9]``                  own_vel      velocity vx, vy, vz (m/s)
``[9:12]``                 own_angvel   angular velocity (rad/s)
``[12:15]``                target_pos   own hover target x, y, z (m); mission data, not GPS
``[15+3k : 18+3k]``        neighbour_k  broadcast ABSOLUTE position of the k-th other
                                        drone (ids in increasing order, skipping i)
=========================  ===========  ===========================================

``obs_dim = 15 + 3 * (N - 1)`` with neighbours, ``15`` without.

Design choices (deviations from upstream, see PLAN.md decisions log):

* Action type defaults to ``VEL``: the policy commands a velocity from its (possibly
  spoofed) GPS reading and the low-level controller tracks it using the true state.
  Our action is a plain 3-D command ``a`` with ``v = SPEED_LIMIT * a`` (``||a||`` clipped
  to 1, SPEED_LIMIT ~= 0.25 m/s). Upstream's (direction, |magnitude|) 4-vector made hovering
  hard to learn: PPO kept commanding "up" and drifted off target.
  Upstream's ``PID`` action is an absolute waypoint, which lets a hover policy ignore
  its observations entirely, so it would be trivially immune to spoofing.
* The hover target is part of the observation, so one parameter-shared network can
  serve every drone.
* Neighbour positions are absolute broadcast positions, so a Byzantine neighbour or a
  swarm-wide common shift can be expressed as edits to specific slices.
* The upstream action buffer is dropped (velocity is already observed).
* ``terminated`` means a crash (out of bounds, over-tilted, or two drones closer than
  ``collision_dist``); ``truncated`` means the episode timed out.

Reward (``reward_type``, computed from the TRUE simulator state):
* ``"exp"`` (default): ``sum_i exp(-d_i / reward_scale)`` with ``d_i = ||target_i - pos_i||``.
  It is positive, so crashing early forfeits reward, and it keeps a gradient all the way to
  the target.
* ``"upstream"``: ``sum_i max(0, 2 - d_i^4)``. It is nearly flat within ~0.4 m of the target:
  PPO trained on it settles ~0.5 m off target (see PLAN.md decisions log). The ``obs_perturbation`` hook only changes what
the policy sees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from swarm_robust.envs.base import ObsLayout, ObsPerturbation, identity_perturbation

OWN_BLOCK = 15  # pos, rpy, vel, angvel, target


@dataclass
class SwarmEnvConfig:
    n_drones: int = 2
    spacing: float = 0.5  # m between neighbouring drones in the start line
    hover_height: float = 1.0  # m, target altitude for every drone
    init_noise: float = 0.05  # m, uniform xy jitter on start positions at each reset
    episode_len_sec: float = 8.0
    xy_bound: float = 2.0  # m, |x| or |y| beyond this is a crash
    z_bound: float = 2.0  # m
    max_tilt: float = 0.4  # rad, |roll| or |pitch| beyond this is a crash
    collision_dist: float = 0.1  # m, centre-to-centre distance counted as a collision
    action_type: str = "vel"  # any gym_pybullet_drones ActionType value
    ctrl_freq: int = 30
    pyb_freq: int = 240
    include_neighbours: bool = True
    reward_type: str = "exp"  # "exp": sum_i exp(-d_i / reward_scale); "upstream": sum_i max(0, 2 - d_i^4)
    reward_scale: float = 0.3  # m, length scale of the "exp" reward
    gui: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.n_drones <= 4:
            raise ValueError(f"n_drones must be in [1, 4], got {self.n_drones}")


def make_layout(n_drones: int, include_neighbours: bool) -> ObsLayout:
    """Build the :class:`ObsLayout` for the observation table in the module docstring."""
    n_nb = n_drones - 1 if include_neighbours else 0
    nb = tuple(slice(OWN_BLOCK + 3 * k, OWN_BLOCK + 3 * k + 3) for k in range(n_nb))
    return ObsLayout(
        obs_dim=OWN_BLOCK + 3 * n_nb,
        own_pos=slice(0, 3),
        own_vel=slice(6, 9),
        neighbour_pos=nb,
        neighbour_pos_frame="absolute",
        pos_dim=3,
        extra={
            "own_rpy": slice(3, 6),
            "own_angvel": slice(9, 12),
            "target_pos": slice(12, 15),
        },
    )


def start_positions(cfg: SwarmEnvConfig, base_z: float) -> np.ndarray:
    """Drones in a line along x, centred on the origin, ``spacing`` apart."""
    xs = (np.arange(cfg.n_drones) - (cfg.n_drones - 1) / 2) * cfg.spacing
    return np.stack([xs, np.zeros(cfg.n_drones), np.full(cfg.n_drones, base_z)], axis=1)


def _make_aviary(cfg: SwarmEnvConfig) -> Any:
    """Create the customised aviary. Imported lazily so MPE-only code skips PyBullet."""
    from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
    from gym_pybullet_drones.utils.enums import ActionType, ObservationType

    class SwarmHoverAviary(MultiHoverAviary):
        """MultiHoverAviary with configurable start/targets, bounds and crash logic."""

        def __init__(self, cfg: SwarmEnvConfig) -> None:
            self.cfg = cfg
            # Collision geometry of the CF2X model is only known after init, so build a
            # provisional start line at the upstream default height and fix z below.
            self._start = start_positions(cfg, base_z=0.1)
            self._rng = np.random.default_rng()
            super().__init__(
                num_drones=cfg.n_drones,
                initial_xyzs=self._start.copy(),
                pyb_freq=cfg.pyb_freq,
                ctrl_freq=cfg.ctrl_freq,
                gui=cfg.gui,
                obs=ObservationType.KIN,
                act=ActionType(cfg.action_type),
            )
            self._start[:, 2] = self.COLLISION_H / 2 - self.COLLISION_Z_OFFSET + 0.1
            self.EPISODE_LEN_SEC = cfg.episode_len_sec
            self.TARGET_POS = self._start.copy()
            self.TARGET_POS[:, 2] = cfg.hover_height

        def reset(self, seed: int | None = None, options: dict | None = None):
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            jitter = self._rng.uniform(-1, 1, size=(self.NUM_DRONES, 3)) * self.cfg.init_noise
            jitter[:, 2] = 0.0
            self.INIT_XYZS = self._start + jitter
            return super().reset(seed=seed, options=options)

        def true_states(self) -> np.ndarray:
            """(N, 20) upstream state vectors: pos, quat, rpy, vel, ang_vel, last rpm."""
            return np.array([self._getDroneStateVector(i) for i in range(self.NUM_DRONES)])

        def crash_status(self) -> dict[str, Any]:
            s = self.true_states()
            pos, rpy = s[:, 0:3], s[:, 7:10]
            out = (np.abs(pos[:, :2]) > self.cfg.xy_bound).any(axis=1) | (pos[:, 2] > self.cfg.z_bound)
            tilt = (np.abs(rpy[:, :2]) > self.cfg.max_tilt).any(axis=1)
            dmin = min_pairwise_distance(pos)
            collided = dmin < self.cfg.collision_dist
            return {
                "out_of_bounds": out,
                "tilted": tilt,
                "min_pair_dist": dmin,
                "collision": bool(collided),
                "crashed": bool(out.any() or tilt.any() or collided),
            }

        def _computeReward(self) -> float:
            d = np.linalg.norm(self.TARGET_POS - self.true_states()[:, 0:3], axis=1)
            if self.cfg.reward_type == "upstream":
                return float(np.maximum(0.0, 2.0 - d**4).sum())
            if self.cfg.reward_type == "exp":
                return float(np.exp(-d / self.cfg.reward_scale).sum())
            raise ValueError(f"unknown reward_type {self.cfg.reward_type!r}")

        def _computeTerminated(self) -> bool:
            # Cached so the wrapper's info dict doesn't recompute it in the same step.
            self.last_crash = self.crash_status()
            return self.last_crash["crashed"]

        def _computeTruncated(self) -> bool:
            return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

        def _computeInfo(self) -> dict[str, Any]:
            return {}

    return SwarmHoverAviary(cfg)


def vel_to_upstream(a: np.ndarray) -> np.ndarray:
    """(N, 3) velocity commands in units of SPEED_LIMIT -> upstream VEL (N, 4): unit dir + speed."""
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    direction = np.where(norm > 1e-6, a / np.maximum(norm, 1e-6), 0.0)
    return np.concatenate([direction, np.minimum(norm, 1.0)], axis=1).astype(np.float32)


def min_pairwise_distance(pos: np.ndarray) -> float:
    """Smallest centre-to-centre distance between any two drones (inf if N == 1)."""
    n = len(pos)
    if n < 2:
        return float("inf")
    diff = pos[:, None, :] - pos[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    return float(d[np.triu_indices(n, k=1)].min())


class PyBulletSwarmEnv(gym.Env):
    """Gymnasium env over the drone swarm with per-agent obs rows and a perturbation hook.

    Implements the :class:`swarm_robust.envs.base.SwarmEnv` contract.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        cfg: SwarmEnvConfig | None = None,
        obs_perturbation: ObsPerturbation | None = None,
    ) -> None:
        self.cfg = cfg or SwarmEnvConfig()
        self.aviary = _make_aviary(self.cfg)
        self.n_agents = self.cfg.n_drones
        self.layout = make_layout(self.n_agents, self.cfg.include_neighbours)
        self.obs_dim = self.layout.obs_dim
        # "vel": our action is a 3-D velocity command a in [-1,1]^3, v = SPEED_LIMIT * a with
        # ||a|| clipped to 1, converted to upstream's (unit direction, |magnitude|) 4-vector.
        self.direct_vel = self.cfg.action_type == "vel"
        self.act_dim = 3 if self.direct_vel else int(self.aviary.action_space.shape[-1])
        self.obs_perturbation = obs_perturbation or identity_perturbation
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.n_agents, self.obs_dim), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(self.n_agents, self.act_dim), dtype=np.float32
        )
        self.t = 0

    # ----------------------------------------------------------------- observation
    def true_obs(self) -> np.ndarray:
        """Unperturbed (N, obs_dim) observation built from the simulator state."""
        s = self.aviary.true_states()
        pos, rpy, vel, angvel = s[:, 0:3], s[:, 7:10], s[:, 10:13], s[:, 13:16]
        own = np.concatenate([pos, rpy, vel, angvel, self.aviary.TARGET_POS], axis=1)
        if not self.cfg.include_neighbours or self.n_agents == 1:
            return own.astype(np.float32)
        nb = np.stack(
            [np.concatenate([pos[j] for j in range(self.n_agents) if j != i]) for i in range(self.n_agents)]
        )
        return np.concatenate([own, nb], axis=1).astype(np.float32)

    def _info(self, true_obs: np.ndarray, crash: dict[str, Any] | None = None) -> dict[str, Any]:
        s = self.aviary.true_states()
        pos = s[:, 0:3]
        err = np.linalg.norm(self.aviary.TARGET_POS - pos, axis=1)
        return {
            "t": self.t,
            "dt": 1.0 / self.cfg.ctrl_freq,
            "true_obs": true_obs,
            "true_pos": pos.copy(),
            "true_vel": s[:, 10:13].copy(),
            "target_pos": self.aviary.TARGET_POS.copy(),
            "pos_error": err,
            **(crash if crash is not None else self.aviary.crash_status()),
        }

    def _emit(self, crash: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        true_obs = self.true_obs()
        info = self._info(true_obs, crash)
        obs = self.obs_perturbation(true_obs.copy(), info, self.t)
        return np.asarray(obs, dtype=np.float32), info

    # ----------------------------------------------------------------- gym API
    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.aviary.reset(seed=seed)
        self.t = 0
        return self._emit()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        actions = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)
        actions = actions.reshape(self.n_agents, self.act_dim)
        if self.direct_vel:
            actions = vel_to_upstream(actions)
        _, reward, terminated, truncated, _ = self.aviary.step(actions)
        self.t += 1
        obs, info = self._emit(crash=self.aviary.last_crash)
        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.aviary.close()
