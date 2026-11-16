"""GPS spoofing attacks in PHYSICAL units (metres): naive step, stealthy ramp, RigidShift.

The attacker adds an offset ``b_i(t)`` to victim i's GPS fix. Following docs/obs_layout.md:

* row i's ``own_pos`` shifts by ``+b_i`` (in MPE's relative frame, row i's landmark and
  neighbour slices shift by ``-b_i``, because MPE computes them from the believed position);
* with ``broadcast=True`` (default, physically consistent) the spoofed drone also BROADCASTS
  its spoofed fix, so the slot for i in every other drone's row shifts by ``+b_i``.

Nothing else in the row is touched. The policy steers its *believed* position onto the
target, so the true drone ends up displaced by ``-b_i``.

Timing: the attack starts at a random onset drawn uniformly from ``[onset_min_s,
onset_max_s]`` (seconds) per episode. ``tau`` below is the time since onset.

Ramp profiles (``|db/dt| <= rate`` always holds, and ``|b| <= cap``):

* ``"constant"``: ``|b| = min(rate * tau, cap)``.
* ``"backloaded"``: the slope grows linearly from 0 to ``rate`` over ``ramp_up_s`` seconds
  and stays at ``rate`` afterwards, so ``|b| = rate * tau^2 / (2 * ramp_up_s)`` early on.
  Little offset early, most of it late: the back-loaded profile of RigidShift (arXiv 2608.06885).

Directions (``direction``), fixed at onset from the TRUE positions (attacker knowledge):

* ``"random"``: a random horizontal unit vector per victim.
* ``"neighbour"`` (harm-seeking): chosen so the victim's TRUE position drifts toward its
  nearest neighbour, i.e. ``b_i`` points from that neighbour to the victim.

Scale: see docs/attacks.md for why ``cap`` values are scaled to the 4 m arena while
``rate`` values keep their physical m/s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from swarm_robust.attacks.base import Attack, PolicyHandle, apply_gps_offsets, horizontal_unit, unit

PROFILES = ("constant", "backloaded")
DIRECTIONS = ("random", "neighbour")


def ramp_magnitude(tau: float, rate: float, cap: float, profile: str, ramp_up_s: float) -> float:
    """Offset size (m) ``tau`` seconds after onset; 0 for ``tau < 0``."""
    if tau <= 0.0:
        return 0.0
    if profile == "constant":
        m = rate * tau
    elif profile == "backloaded":
        m = rate * tau**2 / (2.0 * ramp_up_s) if tau < ramp_up_s else rate * (tau - ramp_up_s / 2.0)
    else:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    return float(min(m, cap))


def harm_directions(true_pos: np.ndarray, victims: np.ndarray, rng: np.random.Generator,
                    direction: str, pos_dim: int) -> np.ndarray:
    """(N, pos_dim) unit offset directions (zero rows for non-victims)."""
    n = true_pos.shape[0]
    dirs = np.zeros((n, pos_dim))
    for v in victims:
        rnd = horizontal_unit(rng, pos_dim)
        if direction == "random" or n == 1:
            dirs[v] = rnd
        elif direction == "neighbour":
            others = [j for j in range(n) if j != v]
            d = np.linalg.norm(true_pos[others] - true_pos[v], axis=1)
            nb = others[int(np.argmin(d))]
            away = true_pos[v] - true_pos[nb]
            away[2:] = 0.0  # horizontal only
            dirs[v] = unit(away, rnd)
        else:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    return dirs


@dataclass
class GpsAttack(Attack):
    """Shared onset / direction / broadcast logic for the own-GPS attacks."""

    onset_min_s: float = 1.0
    onset_max_s: float = 3.0
    direction: str = "random"
    broadcast: bool = True

    space: ClassVar[str] = "physical"

    _onset_s: float = field(default=0.0, init=False, repr=False)
    _dt: float | None = field(default=None, init=False, repr=False)
    _dirs: np.ndarray | None = field(default=None, init=False, repr=False)
    last_offset: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if not 0.0 <= self.onset_min_s <= self.onset_max_s:
            raise ValueError("need 0 <= onset_min_s <= onset_max_s")

    def _reset(self, episode_seed: int) -> None:
        self._onset_s = float(self.rng.uniform(self.onset_min_s, self.onset_max_s))
        self._dt, self._dirs, self.last_offset = None, None, None
        self.onset_step = 0

    def magnitude(self, tau: float) -> float:
        raise NotImplementedError

    def offsets(self, t: int, true_pos: np.ndarray) -> np.ndarray:
        """(N, pos_dim) offsets at step t (metres)."""
        assert self._dt is not None and self.layout is not None
        if t >= self.onset_step and self._dirs is None:
            self._dirs = self._directions(true_pos)
        if self._dirs is None:
            return np.zeros((self.n_agents, self.layout.pos_dim))
        tau = (t - self.onset_step) * self._dt
        return self.magnitude(tau) * self._dirs

    def _directions(self, true_pos: np.ndarray) -> np.ndarray:
        return harm_directions(true_pos, self.victims, self.rng, self.direction, self.layout.pos_dim)

    def perturb(self, obs: np.ndarray, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> np.ndarray:
        if self._dt is None:
            self._dt = float(info["dt"])
            self.onset_step = round(self._onset_s / self._dt)
        b = self.offsets(t, np.asarray(info["true_pos"]))
        self.last_offset = b
        if not np.any(b):
            return obs
        return apply_gps_offsets(obs, self.layout, own=b, broadcast=b if self.broadcast else None)


@dataclass
class GpsStep(GpsAttack):
    """Naive attacker: a sudden fixed offset of ``magnitude`` metres from onset on."""

    magnitude_m: float = 0.5

    name: ClassVar[str] = "gps_step"

    def magnitude(self, tau: float) -> float:
        return self.magnitude_m if tau >= 0.0 else 0.0


@dataclass
class GpsRamp(GpsAttack):
    """Stealthy attacker: offset grows at most ``rate`` m/s up to ``cap`` m."""

    rate: float = 0.2  # m/s
    cap: float = 2.0  # m
    profile: str = "constant"
    ramp_up_s: float = 4.0  # backloaded only: time to reach the full rate

    name: ClassVar[str] = "gps_ramp"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {self.profile!r}")
        if self.rate <= 0 or self.cap <= 0 or self.ramp_up_s <= 0:
            raise ValueError("rate, cap and ramp_up_s must be positive")

    def magnitude(self, tau: float) -> float:
        return ramp_magnitude(tau, self.rate, self.cap, self.profile, self.ramp_up_s)


@dataclass
class RigidShift(GpsRamp):
    """Swarm-wide common shift: the SAME ramp on every drone's GPS, one shared direction.

    Every own position and every broadcast neighbour position moves by the same ``b(t)``,
    so relative geometry is unchanged and only absolute position is wrong (RigidShift,
    arXiv 2608.06885, 2-20 cm/s). ``targets`` is always ``"all"``.
    """

    targets: str = "all"
    rate: float = 0.1

    name: ClassVar[str] = "rigid_shift"

    def __post_init__(self) -> None:
        if self.targets != "all":
            raise ValueError("rigid_shift is swarm-wide: targets must be 'all'")
        if self.direction != "random":
            raise ValueError("rigid_shift uses one shared random direction")
        if not self.broadcast:
            raise ValueError("rigid_shift needs broadcast=True (neighbour positions shift too)")
        super().__post_init__()

    def _directions(self, true_pos: np.ndarray) -> np.ndarray:
        u = horizontal_unit(self.rng, self.layout.pos_dim)
        return np.tile(u, (self.n_agents, 1))
