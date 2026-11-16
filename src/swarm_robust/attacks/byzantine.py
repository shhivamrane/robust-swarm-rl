"""Byzantine neighbour: a compromised drone broadcasts a false position.

Only the slot holding the liar's position in OTHER drones' rows is corrupted. The liar's
own row (its own GPS, which it reads correctly) is untouched. ``targets="one"`` means one
liar; ``"all"`` means every drone lies to every other.

Offset per (observer i, liar j), from onset on:

* ``mode="step"``: fixed ``magnitude_m`` metres;
* ``mode="ramp"``: grows at ``rate`` m/s up to ``cap`` m (constant profile).

Direction (``direction``), fixed at onset from the TRUE positions:

* ``"toward_observer"`` (default): j appears to move toward observer i, which is what would
  make i react (evade or brake) if the policy uses neighbour positions at all;
* ``"random"``: a random horizontal unit vector per (i, j) pair.

Bounds are a DESIGN CHOICE: RESEARCH.md found no source for realistic swarm-message
spoofing magnitudes. Defaults (0.5 m step; 0.2 m/s ramp to 1 m) are in arena units: 0.5 m
is the start spacing of the drones, 1 m is a quarter of the arena width.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from swarm_robust.attacks.base import Attack, PolicyHandle, horizontal_unit, unit
from swarm_robust.attacks.gps import ramp_magnitude

MODES = ("step", "ramp")
BYZ_DIRECTIONS = ("toward_observer", "random")


@dataclass
class Byzantine(Attack):
    mode: str = "ramp"
    magnitude_m: float = 0.5  # step mode
    rate: float = 0.2  # ramp mode, m/s
    cap: float = 1.0  # ramp mode, m
    direction: str = "toward_observer"
    onset_min_s: float = 1.0
    onset_max_s: float = 3.0

    name: ClassVar[str] = "byzantine"
    space: ClassVar[str] = "physical"

    _onset_s: float = field(default=0.0, init=False, repr=False)
    _dt: float | None = field(default=None, init=False, repr=False)
    _dirs: dict[tuple[int, int], np.ndarray] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.direction not in BYZ_DIRECTIONS:
            raise ValueError(f"direction must be one of {BYZ_DIRECTIONS}, got {self.direction!r}")

    def _reset(self, episode_seed: int) -> None:
        self._onset_s = float(self.rng.uniform(self.onset_min_s, self.onset_max_s))
        self._dt, self._dirs = None, None

    def _pair_dirs(self, true_pos: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
        d = self.layout.pos_dim
        out = {}
        for j in self.victims:
            for i in range(self.n_agents):
                if i == j:
                    continue
                rnd = horizontal_unit(self.rng, d)
                if self.direction == "random":
                    out[(i, int(j))] = rnd
                else:
                    toward = true_pos[i] - true_pos[j]
                    toward[2:] = 0.0
                    out[(i, int(j))] = unit(toward, rnd)
        return out

    def magnitude(self, tau: float) -> float:
        if tau < 0.0:
            return 0.0
        if self.mode == "step":
            return self.magnitude_m
        return ramp_magnitude(tau, self.rate, self.cap, "constant", 1.0)

    def perturb(self, obs: np.ndarray, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> np.ndarray:
        if self._dt is None:
            self._dt = float(info["dt"])
            self.onset_step = round(self._onset_s / self._dt)
        if t < self.onset_step or not self.layout.neighbour_pos:
            return obs
        if self._dirs is None:
            self._dirs = self._pair_dirs(np.asarray(info["true_pos"]))
        m = self.magnitude((t - self.onset_step) * self._dt)
        out = obs.copy()
        for (i, j), u in self._dirs.items():
            out[i, self.layout.neighbour_slot(i, j, self.n_agents)] += m * u
        return out
