"""Shared, testbed-agnostic swarm env interface.

Both testbeds (PyBullet drones in ``swarm_env.py`` and the MPE fallback in
``mpe_env.py``) expose the same contract so PPO, attacks and evaluation never
need to know which simulator is underneath:

* ``reset(seed) -> (obs, info)`` and ``step(actions) -> (obs, reward, terminated,
  truncated, info)`` in the Gymnasium style.
* ``obs`` is a float32 array of shape ``(n_agents, obs_dim)``: row ``i`` is what
  agent ``i`` sees. Values are in PHYSICAL units (metres, m/s, rad). Observation
  normalisation is the training code's job, not the env's.
* ``actions`` has shape ``(n_agents, act_dim)`` in ``[-1, 1]``.
* ``reward`` is one scalar team reward. It, and termination, are always computed
  from the TRUE simulator state, never from the perturbed observation.
* ``layout`` (an :class:`ObsLayout`) says which columns of each row are own GPS
  position, own velocity, neighbour positions, etc. Attacks use it to touch only
  the slices they claim to.
* ``obs_perturbation(obs, info, t) -> obs`` is called on every observation
  (including the one returned by ``reset``) before it is handed out. It is the
  identity by default; attacks plug in here. ``info["true_obs"]`` always holds the
  unperturbed observation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

ObsPerturbation = Callable[[np.ndarray, dict[str, Any], int], np.ndarray]


def identity_perturbation(obs: np.ndarray, info: dict[str, Any], t: int) -> np.ndarray:
    """Default hook: return the observation unchanged."""
    return obs


@dataclass(frozen=True)
class ObsLayout:
    """Column slices inside one agent's observation row.

    ``neighbour_pos[k]`` is the slice holding the position of the agent listed in
    ``neighbour_ids[i][k]`` as seen by agent ``i`` (the order is the same for every
    row: all other agents in increasing id order).
    """

    obs_dim: int
    own_pos: slice
    own_vel: slice
    neighbour_pos: tuple[slice, ...] = ()
    neighbour_pos_frame: str = "absolute"  # "absolute" (broadcast position) or "relative"
    pos_dim: int = 3
    extra: dict[str, slice] = field(default_factory=dict)

    def neighbour_ids(self, agent: int, n_agents: int) -> list[int]:
        """Ids of the agents whose positions fill ``neighbour_pos`` in row ``agent``."""
        return [j for j in range(n_agents) if j != agent]

    def neighbour_slot(self, observer: int, neighbour: int, n_agents: int) -> slice:
        """Slice in ``observer``'s row holding ``neighbour``'s position."""
        k = self.neighbour_ids(observer, n_agents).index(neighbour)
        return self.neighbour_pos[k]

    def describe(self) -> str:
        """Human-readable table of the layout, one line per named slice."""
        rows = [("own_pos", self.own_pos), ("own_vel", self.own_vel)]
        rows += [(f"neighbour_pos[{k}]", s) for k, s in enumerate(self.neighbour_pos)]
        rows += list(self.extra.items())
        rows.sort(key=lambda r: r[1].start)
        return "\n".join(f"{name:<20} [{s.start}:{s.stop})" for name, s in rows)


class SwarmEnv(Protocol):
    """Structural type implemented by every testbed wrapper."""

    n_agents: int
    obs_dim: int
    act_dim: int
    layout: ObsLayout
    obs_perturbation: ObsPerturbation

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]: ...

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]: ...

    def close(self) -> None: ...
