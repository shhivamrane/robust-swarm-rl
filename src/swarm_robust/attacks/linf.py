"""Attacks in NORMALISED observation space: Gaussian noise, FGSM and PGD (l_inf).

All three edit the whole observation row of each target drone (every feature, as in the
standard robust-RL threat model) and act from step 0. ``eps`` and ``sigma`` are in units of
the policy's normalised features (one unit = one running std of that feature).

Objectives for FGSM / PGD (``objective``):

* ``"kl"`` (MAD-style, Zhang et al. 2020): maximise ``KL(pi(.|s) || pi(.|s + delta))``,
  i.e. push the action distribution as far as possible from the clean one. The gradient is
  zero at ``delta = 0``, so both attacks start from a random point inside the ball.
* ``"value"``: minimise the critic's value of the perturbed observation, ``V(s + delta)``,
  i.e. make the drone believe it is in a bad state. Starts from ``delta = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch.distributions import kl_divergence

from swarm_robust.attacks.base import Attack, PolicyHandle

OBJECTIVES = ("kl", "value")


@dataclass
class GaussianNoise(Attack):
    """i.i.d. N(0, sigma^2) noise on every normalised feature of the target rows."""

    sigma: float = 0.1

    name: ClassVar[str] = "gaussian"
    space: ClassVar[str] = "normalised"

    def perturb(self, z: torch.Tensor, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> torch.Tensor:
        noise = torch.as_tensor(self.rng.standard_normal(z.shape), dtype=z.dtype) * self.sigma
        mask = torch.as_tensor(self.victim_mask(), dtype=z.dtype).unsqueeze(-1)
        return z + noise * mask


@dataclass
class GradientAttack(Attack):
    """Shared code for FGSM and PGD."""

    eps: float = 0.1
    objective: str = "kl"

    space: ClassVar[str] = "normalised"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")

    def _mask(self, z: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.victim_mask(), dtype=z.dtype).unsqueeze(-1)

    def _random_init(self, z: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.as_tensor(self.rng.uniform(-scale, scale, z.shape), dtype=z.dtype)

    def _gain(self, z: torch.Tensor, z_adv: torch.Tensor, policy: PolicyHandle, mask: torch.Tensor) -> torch.Tensor:
        """Scalar the attacker MAXIMISES, summed over target drones."""
        m = mask.squeeze(-1)
        if self.objective == "kl":
            with torch.no_grad():
                clean = policy.agent.dist(z.unsqueeze(0))
            adv = policy.agent.dist(z_adv.unsqueeze(0))
            kl = kl_divergence(clean, adv).sum(-1).squeeze(0)  # (N,)
            return (kl * m).sum()
        v = policy.agent.value(z_adv.unsqueeze(0)).squeeze(0)  # (N,)
        return -(v * m).sum()

    def _step(self, z: torch.Tensor, delta: torch.Tensor, alpha: float, policy: PolicyHandle,
              mask: torch.Tensor) -> torch.Tensor:
        delta = delta.detach().requires_grad_(True)
        gain = self._gain(z, z + delta * mask, policy, mask)
        (grad,) = torch.autograd.grad(gain, delta)
        delta = delta.detach() + alpha * grad.sign()
        return delta.clamp(-self.eps, self.eps)

    def _run(self, z: torch.Tensor, policy: PolicyHandle | None, steps: int, alpha: float,
             init_scale: float) -> torch.Tensor:
        if policy is None:
            raise ValueError(f"{self.name} needs the policy (pass a PolicyHandle)")
        z = z.detach()
        mask = self._mask(z)
        delta = self._random_init(z, init_scale) if self.objective == "kl" else torch.zeros_like(z)
        with torch.enable_grad():
            for _ in range(steps):
                delta = self._step(z, delta, alpha, policy, mask)
        return (z + delta * mask).detach()


@dataclass
class FGSM(GradientAttack):
    """One signed-gradient step of size eps (from a random start for the KL objective)."""

    name: ClassVar[str] = "fgsm"

    def perturb(self, z: torch.Tensor, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> torch.Tensor:
        return self._run(z, policy, steps=1, alpha=self.eps, init_scale=self.eps / 2)


@dataclass
class PGD(GradientAttack):
    """``steps`` projected signed-gradient steps of size ``alpha_frac * eps`` (Madry et al.)."""

    steps: int = 10
    alpha_frac: float = 0.25

    name: ClassVar[str] = "pgd"

    def perturb(self, z: torch.Tensor, info: dict[str, Any], t: int, policy: PolicyHandle | None) -> torch.Tensor:
        return self._run(z, policy, steps=self.steps, alpha=self.alpha_frac * self.eps, init_scale=self.eps)
