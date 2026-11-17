"""PPO, normaliser, checkpoint and CLI tests. Use MPE (fast) unless PyBullet is the point."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch

from swarm_robust.algos.ppo import PPOConfig, load_policy, train
from swarm_robust.envs.vec import EnvSpec, SubprocVecEnv, SyncVecEnv
from swarm_robust.eval.rollout import evaluate
from swarm_robust.utils.checkpoint import load_checkpoint
from swarm_robust.utils.normalizer import ObsNormalizer

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mpe2") is None, reason="mpe2 not installed")
SPEC = EnvSpec("mpe", 2)


def tiny(**kw) -> PPOConfig:
    base = {"total_steps": 128, "num_envs": 1, "num_steps": 32, "update_epochs": 1,
            "num_minibatches": 2, "checkpoint_every": 2}
    return PPOConfig(**{**base, **kw})


def test_normalizer_roundtrip_and_stats() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 2.0, size=(5000, 3)).astype(np.float32)
    n = ObsNormalizer(3, clip=None)
    n.update(x)
    np.testing.assert_allclose(n.rms.mean, 5.0, atol=0.1)
    np.testing.assert_allclose(n.std, 2.0, atol=0.1)
    np.testing.assert_allclose(n.denormalize(n.normalize(x[:10])), x[:10], atol=1e-4)
    t = torch.as_tensor(x[:10])
    np.testing.assert_allclose(n.normalize_t(t).numpy(), n.normalize(x[:10]), atol=1e-5)
    n.frozen = True
    n.update(x + 100)
    np.testing.assert_allclose(n.rms.mean, 5.0, atol=0.1)


def test_vec_envs_agree_on_shapes() -> None:
    for venv in (SyncVecEnv(SPEC, 1), SubprocVecEnv(SPEC, 2)):
        obs = venv.reset(seed=0)
        assert obs.shape == (venv.num_envs, 2, venv.obs_dim)
        a = np.zeros((venv.num_envs, 2, venv.act_dim), np.float32)
        for _ in range(30):  # MPE episodes are 25 steps, so at least one episode ends
            obs, r, _te, _tr, final, _eps = venv.step(a)
        assert r.shape == (venv.num_envs,) and final.shape == obs.shape
        venv.close()


def test_train_runs_and_checkpoints(tmp_path) -> None:
    res = train(tiny(), SPEC, seed=0, ckpt_dir=str(tmp_path))
    assert res.global_step == 128
    assert (tmp_path / "latest.pt").exists() and (tmp_path / "final.pt").exists()
    agent, norm, ck = load_policy(str(tmp_path))
    assert norm.frozen and ck["global_step"] == 128
    ev = evaluate(agent, norm, SPEC, episodes=2, seed=0)
    assert set(ev["mean"]) >= {"return", "success", "crashed", "pos_error"}
    assert len(ev["episodes"]) == 2


def test_hooks_are_called(tmp_path) -> None:
    calls = {"perturb": 0, "extra": 0}
    seen_progress = []

    def perturb_fn(obs, ctx):
        calls["perturb"] += 1
        assert ctx.raw_obs.shape == obs.shape
        return obs + 0.5

    def extra_loss_fn(batch, agent):
        calls["extra"] += 1
        seen_progress.append(batch["progress"])
        assert torch.allclose(batch["obs"], batch["obs_clean"] + 0.5, atol=1e-5)
        return 0.0 * agent.actor_mean(batch["obs"]).sum(), {"dummy": 1.0}

    train(tiny(), SPEC, seed=0, ckpt_dir=str(tmp_path), perturb_fn=perturb_fn, extra_loss_fn=extra_loss_fn)
    assert calls["perturb"] == 128  # one call per rollout step
    assert calls["extra"] == 4 * 2  # 4 updates x 1 epoch x 2 minibatches
    assert seen_progress[0] == 0.0 and seen_progress[-1] == pytest.approx(0.75)


def test_resume_continues_counters(tmp_path) -> None:
    train(tiny(total_steps=64), SPEC, seed=0, ckpt_dir=str(tmp_path))
    ck = load_checkpoint(tmp_path)
    assert ck["update"] == 2
    res = train(tiny(total_steps=128), SPEC, seed=0, ckpt_dir=str(tmp_path), resume_payload=ck)
    assert res.global_step == 128
    assert load_checkpoint(tmp_path)["update"] == 4


def test_centralised_value_shapes(tmp_path) -> None:
    res = train(tiny(centralised_value=True), SPEC, seed=0, ckpt_dir=str(tmp_path))
    v = res.agent.value(torch.zeros(5, 2, res.agent.obs_dim))
    assert v.shape == (5, 2) and torch.allclose(v[:, 0], v[:, 1])


def test_train_cli_smoke_overrides(tmp_path) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train as train_script

    _tc, pc, _dc = train_script.parse_args(["--env", "mpe", "--smoke", "--total-steps", "256"])
    assert pc.total_steps == 256 and pc.num_envs == 2  # explicit value beats smoke default
    ev = train_script.main(["--env", "mpe", "--smoke", "--num-envs", "1", "--wandb", "disabled",
                            "--run-root", str(tmp_path)])
    assert "return" in ev["mean"]
    assert (tmp_path / "mpe_n2_none_s0_smoke" / "progress.csv").exists()


def test_time_limit_stops_cleanly(tmp_path) -> None:
    res = train(tiny(time_limit_h=1e-9), SPEC, seed=0, ckpt_dir=str(tmp_path))
    assert not res.complete and res.global_step == 32  # stopped after the first update
    assert (tmp_path / "latest.pt").exists() and not (tmp_path / "final.pt").exists()
    assert load_checkpoint(tmp_path)["update"] == 1
