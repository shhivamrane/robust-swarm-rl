"""Training-time defences (M5), plugged into ``algos.ppo.train`` through its hooks.

``build_defence(name, cfg)`` returns a :class:`Defence` with up to three parts:

* ``perturb_fn``: edits the NORMALISED obs the actor sees during rollouts
  (``noise``: Gaussian augmentation; ``pgd_at``: PGD adversarial training). The critic
  always sees the clean obs.
* ``extra_loss_fn``: an extra loss on every PPO minibatch (``sa_reg``: SA-PPO-style KL
  smoothness regulariser).
* ``obs_aug``: a spec for env-level PHYSICAL augmentation installed inside each training
  env (``ramp_aug``: random GPS ramps). Here the critic and the normaliser see the spoofed
  obs too, because the drone itself genuinely receives the spoofed fix.

| name | what | key settings (``DefenceConfig``) |
|---|---|---|
| ``none`` | vanilla PPO | - |
| ``noise`` | z + N(0, sigma^2) on every feature, every step | ``noise_sigma`` |
| ``pgd_at`` | with prob ``pgd_prob`` per env and step, PGD-KL l_inf at eps | ``eps``, ``pgd_prob``, ``pgd_steps`` |
| ``sa_reg`` | loss += kappa * max_{|d|<=eps} KL(pi(s) || pi(s+d)) via PGD | ``eps``, ``sa_kappa``, ``sa_steps`` |
| ``ramp_aug`` | with prob ``ramp_prob`` per episode, a random GPS ramp / RigidShift | ``ramp_prob`` |

``eps`` is scheduled linearly from 0 to its target over the first ``eps_warmup`` fraction
of training, as SA-PPO and ATLA do.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.distributions import kl_divergence

from swarm_robust.algos.ppo import Agent, PerturbContext

DEFENCES = ["none", "noise", "pgd_at", "sa_reg", "ramp_aug"]


@dataclass
class DefenceConfig:
    noise_sigma: float = field(default=0.5, metadata={"help": "noise: std in normalised obs units"})
    eps: float = field(default=0.5, metadata={"help": "pgd_at / sa_reg: target l_inf radius (normalised units)"})
    eps_warmup: float = field(default=0.3, metadata={"help": "fraction of training over which eps ramps 0 -> eps"})
    pgd_prob: float = field(default=0.5, metadata={"help": "pgd_at: prob. an env's obs is attacked at a step"})
    pgd_steps: int = field(default=10, metadata={"help": "pgd_at: PGD steps per rollout step"})
    sa_kappa: float = field(default=0.3, metadata={"help": "sa_reg: weight of the KL regulariser"})
    sa_steps: int = field(default=5, metadata={"help": "sa_reg: PGD steps for the inner maximisation"})
    ramp_prob: float = field(default=0.5, metadata={"help": "ramp_aug: prob. an episode carries a GPS attack"})


@dataclass
class Defence:
    name: str
    perturb_fn: Callable[[torch.Tensor, PerturbContext], torch.Tensor] | None = None
    extra_loss_fn: Callable[[dict[str, Any], Agent], tuple[torch.Tensor, dict[str, float]]] | None = None
    obs_aug: dict[str, Any] | None = None


def eps_schedule(target: float, progress: float, warmup: float) -> float:
    """Linear 0 -> target over the first ``warmup`` fraction of training, then constant."""
    if warmup <= 0:
        return target
    return target * min(1.0, progress / warmup)


def pgd_kl(agent: Agent, z: torch.Tensor, eps: float, steps: int, gen: torch.Generator,
           alpha_frac: float = 0.25) -> torch.Tensor:
    """Batched PGD maximising KL(pi(.|z) || pi(.|z + d)) over |d|_inf <= eps; returns d.

    ``z`` has any leading shape (..., N, D). Agent parameters get no gradient here. Starts
    from a uniform random point in the ball (the KL gradient is zero at d = 0).
    """
    z = z.detach()
    with torch.no_grad():
        clean = agent.dist(z)
    d = (torch.rand(z.shape, generator=gen) * 2 - 1) * eps
    alpha = alpha_frac * eps
    with torch.enable_grad():
        for _ in range(steps):
            d.requires_grad_(True)
            kl = kl_divergence(clean, agent.dist(z + d)).sum()
            (g,) = torch.autograd.grad(kl, d)
            d = (d.detach() + alpha * g.sign()).clamp(-eps, eps)
    return d.detach()


def _torch_gen(ctx_rng: Any) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(ctx_rng.integers(2**62)))
    return g


def build_defence(name: str, cfg: DefenceConfig) -> Defence:
    if name == "none":
        return Defence(name)

    if name == "noise":
        def noise_fn(z: torch.Tensor, ctx: PerturbContext) -> torch.Tensor:
            return z + torch.as_tensor(ctx.rng.standard_normal(z.shape), dtype=z.dtype) * cfg.noise_sigma
        return Defence(name, perturb_fn=noise_fn)

    if name == "pgd_at":
        def pgd_fn(z: torch.Tensor, ctx: PerturbContext) -> torch.Tensor:
            eps = eps_schedule(cfg.eps, ctx.progress, cfg.eps_warmup)
            mask = torch.as_tensor(ctx.rng.random(z.shape[0]) < cfg.pgd_prob)
            if eps <= 0 or not mask.any():
                return z
            out = z.clone()
            out[mask] = z[mask] + pgd_kl(ctx.agent, z[mask], eps, cfg.pgd_steps, _torch_gen(ctx.rng))
            return out
        return Defence(name, perturb_fn=pgd_fn)

    if name == "sa_reg":
        gen = torch.Generator()
        gen.manual_seed(12345)  # re-seeded from the run seed by train.py via seed_defence()

        def sa_loss(mb: dict[str, Any], agent: Agent) -> tuple[torch.Tensor, dict[str, float]]:
            eps = eps_schedule(cfg.eps, float(mb["progress"]), cfg.eps_warmup)
            if eps <= 0:
                return torch.zeros(()), {"sa_kl": 0.0, "sa_eps": 0.0}
            z = mb["obs_clean"]
            d = pgd_kl(agent, z, eps, cfg.sa_steps, gen)
            with torch.no_grad():
                clean = agent.dist(z)  # stop-gradient target: the regulariser moves pi(s + d) toward pi(s)
            kl = kl_divergence(clean, agent.dist(z + d)).sum(-1).mean()
            return cfg.sa_kappa * kl, {"sa_kl": float(kl.item()), "sa_eps": eps}

        sa_loss.generator = gen  # type: ignore[attr-defined]
        return Defence(name, extra_loss_fn=sa_loss)

    if name == "ramp_aug":
        return Defence(name, obs_aug={"kind": "ramp_aug", "prob": cfg.ramp_prob})

    raise ValueError(f"unknown defence {name!r}; expected one of {DEFENCES}")


def seed_defence(defence: Defence, seed: int) -> None:
    """Make the defence's own RNG (sa_reg's PGD start) depend on the run seed."""
    gen = getattr(defence.extra_loss_fn, "generator", None)
    if gen is not None:
        gen.manual_seed(seed * 7919 + 1)
