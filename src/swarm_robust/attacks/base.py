"""Common attack interface and helpers shared by every attack.

Every attack is an object with

* ``reset(episode_seed, n_agents, layout)``: draw this episode's randomness (victim, onset
  time, direction, noise) from a NumPy Generator seeded with ``episode_seed``.
* ``__call__(obs, info, t, policy=None) -> obs'``: perturb one observation.
* ``targets``: ``"one"`` (one victim drone, chosen by ``victim`` or at random per episode)
  or ``"all"`` (every drone).
* ``space``: ``"physical"`` attacks receive and return the raw ``(N, obs_dim)`` NumPy obs in
  metres (GPS step/ramp, RigidShift, Byzantine). Their signature matches the env's
  ``obs_perturbation`` hook, so they can be installed on an env directly. ``"normalised"``
  attacks (Gaussian, FGSM, PGD) receive and return the NORMALISED ``(N, obs_dim)`` torch
  tensor and need ``policy`` (a :class:`PolicyHandle`) for gradients.
* ``onset_step``: first step at which the attack is active (0 for l_inf attacks). The
  detector's time-to-detect is measured from here.

Attacks never see or change the simulator state, so reward and termination stay on the
TRUE state (``tests/test_attacks.py`` checks this).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

import numpy as np

from swarm_robust.algos.ppo import Agent
from swarm_robust.envs.base import ObsLayout
from swarm_robust.utils.normalizer import ObsNormalizer

TARGETS = ("one", "all")


@dataclass
class PolicyHandle:
    """What gradient attacks need from the victim: the network and its frozen normaliser."""

    agent: Agent
    normalizer: ObsNormalizer


@dataclass
class Attack:
    """Base class. Subclasses add parameters as dataclass fields and override ``perturb``."""

    targets: str = "one"
    victim: int | None = None  # with targets="one": fixed victim id, or None = random per episode

    name: ClassVar[str] = "base"
    space: ClassVar[str] = "physical"

    # per-episode state (not parameters)
    rng: np.random.Generator = field(default_factory=np.random.default_rng, init=False, repr=False)
    n_agents: int = field(default=0, init=False, repr=False)
    layout: ObsLayout | None = field(default=None, init=False, repr=False)
    victims: np.ndarray = field(default_factory=lambda: np.zeros(0, int), init=False, repr=False)
    onset_step: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.targets not in TARGETS:
            raise ValueError(f"targets must be one of {TARGETS}, got {self.targets!r}")

    # ----------------------------------------------------------------- interface
    def reset(self, episode_seed: int, n_agents: int, layout: ObsLayout) -> None:
        self.rng = np.random.default_rng(episode_seed)
        self.n_agents, self.layout = n_agents, layout
        if self.targets == "all":
            self.victims = np.arange(n_agents)
        else:
            v = self.victim if self.victim is not None else int(self.rng.integers(n_agents))
            if not 0 <= v < n_agents:
                raise ValueError(f"victim {v} out of range for {n_agents} agents")
            self.victims = np.array([v])
        self.onset_step = 0
        self._reset(episode_seed)

    def _reset(self, episode_seed: int) -> None:
        """Subclass hook for extra per-episode randomness."""

    def __call__(self, obs: Any, info: dict[str, Any], t: int, policy: PolicyHandle | None = None) -> Any:
        if self.layout is None:
            raise RuntimeError(f"{type(self).__name__}.reset() must be called before use")
        return self.perturb(obs, info, t, policy)

    def perturb(self, obs: Any, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> Any:
        raise NotImplementedError

    # ----------------------------------------------------------------- bookkeeping
    def params(self) -> dict[str, Any]:
        """Parameters only (for CSV rows and labels)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.init}

    def victim_mask(self) -> np.ndarray:
        m = np.zeros(self.n_agents, bool)
        m[self.victims] = True
        return m


@dataclass
class NoAttack(Attack):
    """Clean rollouts. Used for the clean baseline and detector false-alarm checks."""

    name: ClassVar[str] = "none"

    def perturb(self, obs: np.ndarray, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> np.ndarray:
        return obs


# --------------------------------------------------------------------------- GPS helpers
def horizontal_unit(rng: np.random.Generator, pos_dim: int) -> np.ndarray:
    """Random unit vector in the horizontal plane (x, y); z component 0 for 3-D."""
    ang = rng.uniform(0.0, 2.0 * np.pi)
    u = np.zeros(pos_dim)
    u[0], u[1] = np.cos(ang), np.sin(ang)
    return u


def unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else fallback


def apply_gps_offsets(obs: np.ndarray, layout: ObsLayout, own: np.ndarray | None = None,
                      broadcast: np.ndarray | None = None) -> np.ndarray:
    """Apply per-drone GPS offsets (metres) consistently to a raw (N, obs_dim) observation.

    ``own[i]`` is the error in drone i's OWN position fix: it shifts row i's ``own_pos``.
    In the relative frame (MPE) every relative slice of row i (landmarks, neighbours) is
    computed from the believed own position, so they shift by ``-own[i]``.

    ``broadcast[i]`` is the error in the position drone i BROADCASTS: it shifts the slot for
    i in every other row j. A spoofed drone broadcasts its spoofed fix, so for own-GPS
    attacks ``broadcast = own``; a Byzantine liar has ``own = 0, broadcast != 0``.

    Touches nothing else (rpy, velocity, angular velocity, target).
    """
    out = obs.copy()
    n = obs.shape[0]
    d = layout.pos_dim
    rel = layout.neighbour_pos_frame == "relative"
    if own is not None:
        for i in range(n):
            if not np.any(own[i]):
                continue
            out[i, layout.own_pos] += own[i]
            if rel:
                lm = layout.extra.get("landmark_rel")
                if lm is not None:
                    out[i, lm] -= np.tile(own[i], (lm.stop - lm.start) // d)
                for s in layout.neighbour_pos:
                    out[i, s] -= own[i]
    if broadcast is not None and layout.neighbour_pos:
        for i in range(n):
            if not np.any(broadcast[i]):
                continue
            for j in range(n):
                if j != i:
                    out[j, layout.neighbour_slot(j, i, n)] += broadcast[i]
    return out
