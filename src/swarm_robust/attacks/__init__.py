"""Attack library (M4). See ``base.py`` for the common interface and docs/attacks.md.

Build attacks by name with :func:`make_attack`, e.g.
``make_attack("gps_ramp", rate=0.5, cap=2.0, profile="backloaded", targets="all")``.
"""

from __future__ import annotations

from typing import Any

from swarm_robust.attacks.base import Attack, NoAttack, PolicyHandle, apply_gps_offsets
from swarm_robust.attacks.byzantine import Byzantine
from swarm_robust.attacks.gps import GpsRamp, GpsStep, RigidShift, ramp_magnitude
from swarm_robust.attacks.linf import FGSM, PGD, GaussianNoise

ATTACKS: dict[str, type[Attack]] = {
    cls.name: cls for cls in (NoAttack, GaussianNoise, FGSM, PGD, GpsStep, GpsRamp, RigidShift, Byzantine)
}

__all__ = [
    "ATTACKS",
    "FGSM",
    "PGD",
    "Attack",
    "Byzantine",
    "GaussianNoise",
    "GpsRamp",
    "GpsStep",
    "NoAttack",
    "PolicyHandle",
    "RigidShift",
    "apply_gps_offsets",
    "attack_label",
    "make_attack",
    "ramp_magnitude",
]


def make_attack(name: str, **params: Any) -> Attack:
    if name not in ATTACKS:
        raise ValueError(f"unknown attack {name!r}; known: {sorted(ATTACKS)}")
    return ATTACKS[name](**params)


# Parameters shown in labels, in this order, when given explicitly in the config.
_LABEL_KEYS = ("sigma", "eps", "objective", "magnitude_m", "rate", "cap", "profile", "direction", "mode")
_SHORT = {"magnitude_m": "mag"}


def attack_label(attack: Attack, explicit: dict[str, Any]) -> str:
    """Readable id from the explicitly-set parameters, e.g. ``gps_ramp_rate0.5_cap2_backloaded_all``."""
    parts = [attack.name]
    for k in _LABEL_KEYS:
        if k in explicit:
            v = explicit[k]
            num = isinstance(v, (int, float)) and not isinstance(v, bool)
            parts.append(f"{_SHORT.get(k, k)}{v:g}" if num else str(v))
    if attack.name != "none":
        parts.append(attack.targets)
    return "_".join(parts)
