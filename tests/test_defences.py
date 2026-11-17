"""M5 defences: schedules, PGD inner loop, hooks, ramp augmentation, --smoke for each."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import kl_divergence

from swarm_robust.algos.ppo import PerturbContext, PPOConfig, build_agent
from swarm_robust.defences import DEFENCES, DefenceConfig, build_defence, eps_schedule, pgd_kl
from swarm_robust.defences.ramp_aug import RampAugmenter
from swarm_robust.envs.swarm_env import make_layout
from swarm_robust.envs.vec import EnvSpec
from swarm_robust.utils.normalizer import ObsNormalizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train


@pytest.fixture
def agent():
    torch.manual_seed(0)
    a = build_agent(PPOConfig(), 18, 3, 2)
    with torch.no_grad():
        a.actor_mean[-1].weight.mul_(100)
    return a


def ctx(agent, progress=1.0, seed=0, E=4):
    return PerturbContext(agent, ObsNormalizer(18), np.zeros((E, 2, 18)), make_layout(2, True), 0, progress,
                          np.random.default_rng(seed))


def test_eps_schedule():
    assert eps_schedule(0.5, 0.0, 0.3) == 0.0
    assert np.isclose(eps_schedule(0.5, 0.15, 0.3), 0.25)
    assert eps_schedule(0.5, 0.9, 0.3) == 0.5
    assert eps_schedule(0.5, 0.0, 0.0) == 0.5


def test_pgd_kl_in_ball_and_beats_random(agent):
    z = torch.randn(8, 2, 18)
    g = torch.Generator().manual_seed(0)
    d = pgd_kl(agent, z, 0.3, 10, g)
    assert d.abs().max() <= 0.3 + 1e-6
    clean = agent.dist(z)
    kl_pgd = kl_divergence(clean, agent.dist(z + d)).sum()
    kl_rand = kl_divergence(clean, agent.dist(z + (torch.rand_like(z) * 2 - 1) * 0.3)).sum()
    assert kl_pgd > kl_rand
    assert all(p.grad is None for p in agent.parameters())


def test_noise_and_pgd_at_perturb(agent):
    z = torch.randn(4, 2, 18)
    noisy = build_defence("noise", DefenceConfig(noise_sigma=0.5)).perturb_fn(z, ctx(agent))
    assert 0.3 < (noisy - z).std() < 0.7
    pgd = build_defence("pgd_at", DefenceConfig(eps=0.2, pgd_prob=1.0, pgd_steps=3)).perturb_fn
    out = pgd(z, ctx(agent))
    assert (out - z).abs().max() <= 0.2 + 1e-6 and (out - z).abs().max() > 0.1
    assert torch.equal(pgd(z, ctx(agent, progress=0.0)), z)  # eps scheduled to 0 at the start
    half = build_defence("pgd_at", DefenceConfig(eps=0.2, pgd_prob=0.5, pgd_steps=2)).perturb_fn
    changed = [(half(torch.randn(64, 2, 18), ctx(agent, seed=s)) != 0).any() for s in range(2)]
    assert all(changed)


def test_sa_reg_loss_has_gradient(agent):
    d = build_defence("sa_reg", DefenceConfig(eps=0.3, sa_kappa=1.0, sa_steps=3))
    mb = {"obs_clean": torch.randn(16, 2, 18), "progress": 1.0}
    loss, logs = d.extra_loss_fn(mb, agent)
    assert loss.item() > 0 and logs["sa_kl"] > 0 and logs["sa_eps"] == 0.3
    loss.backward()
    assert agent.actor_mean[0].weight.grad is not None and agent.actor_mean[0].weight.grad.abs().sum() > 0
    zero, _ = d.extra_loss_fn({**mb, "progress": 0.0}, agent)
    assert zero.item() == 0.0


def test_ramp_augmenter_rate_slices_and_seeding():
    lay = make_layout(2, True)
    obs = np.random.default_rng(0).normal(size=(2, lay.obs_dim)).astype(np.float32)
    info = {"dt": 1 / 30, "true_pos": np.array([[0.0, 0, 1], [0.5, 0, 1]])}
    gps_cols = set(range(lay.own_pos.start, lay.own_pos.stop)) | {
        c for s in lay.neighbour_pos for c in range(s.start, s.stop)}

    def run(seed):
        aug = RampAugmenter(2, lay, prob=0.5)
        aug.seed(seed)
        touched = []
        for _ep in range(200):
            for t in range(150):
                out = aug(obs, info, t)
                cols = set(np.nonzero((out != obs).any(axis=0))[0].tolist())
                assert cols <= gps_cols
                touched.append(bool(cols))
        return aug.attacked / aug.episodes, touched

    frac, touched = run(3)
    assert 0.38 < frac < 0.62 and any(touched)
    assert run(3)[1] == touched  # same seed -> same augmentation stream


def test_envspec_obs_aug_hook_and_without_aug():
    spec = EnvSpec("mpe", 3, obs_aug={"kind": "ramp_aug", "prob": 1.0})
    env = spec.make()
    try:
        assert isinstance(env.obs_perturbation, RampAugmenter)
    finally:
        env.close()
    assert spec.without_aug().obs_aug is None


@pytest.mark.parametrize("defence", DEFENCES)
def test_each_defence_passes_smoke(defence, tmp_path):
    ev = train.main(["--env", "mpe", "--n-drones", "3", "--defence", defence, "--smoke", "--wandb", "disabled",
                     "--run-root", str(tmp_path), "--num-envs", "1"])
    assert np.isfinite(ev["mean"]["return"])
    run = next(tmp_path.iterdir())
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["train"]["defence"] == defence and "defence" in cfg
    assert json.loads((run / "status.json").read_text())["complete"]
    if defence == "sa_reg":
        assert "extra/sa_kl" in (run / "progress.csv").read_text()
