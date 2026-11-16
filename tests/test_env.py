"""Env contract tests, run for every testbed that is installed."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from swarm_robust.envs import make_env

ENVS = [
    pytest.param("pybullet", marks=pytest.mark.skipif(
        importlib.util.find_spec("gym_pybullet_drones") is None, reason="gym-pybullet-drones not installed")),
    pytest.param("mpe", marks=pytest.mark.skipif(
        importlib.util.find_spec("mpe2") is None, reason="mpe2 not installed")),
]
N_STEPS = 20


def _actions(env, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1, 1, size=(env.n_agents, env.act_dim)).astype(np.float32)


@pytest.mark.parametrize("name", ENVS)
@pytest.mark.parametrize("n", [2, 3])
def test_reset_step_shapes(name: str, n: int) -> None:
    env = make_env(name, n_agents=n)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (n, env.obs_dim) == (n, env.layout.obs_dim)
    assert obs.dtype == np.float32
    rng = np.random.default_rng(0)
    for _ in range(N_STEPS):
        obs, r, term, trunc, _ = env.step(_actions(env, rng))
        assert obs.shape == (n, env.obs_dim)
        assert np.isfinite(r)
        assert isinstance(term, bool) and isinstance(trunc, bool)
        if term or trunc:
            break
    env.close()


@pytest.mark.parametrize("name", ENVS)
def test_layout_matches_true_state(name: str) -> None:
    env = make_env(name, n_agents=3)
    obs, info = env.reset(seed=1)
    lay = env.layout
    np.testing.assert_allclose(obs[:, lay.own_pos], info["true_pos"], atol=1e-5)
    np.testing.assert_allclose(obs[:, lay.own_vel], info["true_vel"], atol=1e-5)
    for i in range(env.n_agents):
        for j in lay.neighbour_ids(i, env.n_agents):
            seen = obs[i, lay.neighbour_slot(i, j, env.n_agents)]
            expected = info["true_pos"][j]
            if lay.neighbour_pos_frame == "relative":
                expected = expected - info["true_pos"][i]
            np.testing.assert_allclose(seen, expected, atol=1e-5)
    env.close()


@pytest.mark.parametrize("name", ENVS)
def test_perturbation_hook_applied(name: str) -> None:
    env = make_env(name, n_agents=2)
    calls: list[int] = []

    def hook(obs, info, t):
        calls.append(t)
        obs = obs.copy()
        obs[:, env.layout.own_pos] += 5.0
        return obs

    env.obs_perturbation = hook
    obs, info = env.reset(seed=0)
    delta = obs - info["true_obs"]
    assert np.allclose(delta[:, env.layout.own_pos], 5.0)
    mask = np.ones(env.obs_dim, bool)
    mask[env.layout.own_pos] = False
    assert np.allclose(delta[:, mask], 0.0), "hook must only change what it edits"
    env.step(np.zeros((env.n_agents, env.act_dim), np.float32))
    assert calls == [0, 1]
    env.close()


@pytest.mark.parametrize("name", ENVS)
def test_reward_uses_true_state(name: str) -> None:
    """Same seed + same actions => identical rewards whether or not obs are perturbed."""
    clean = make_env(name, n_agents=2)
    attacked = make_env(name, n_agents=2)
    attacked.obs_perturbation = lambda obs, info, t: obs + 3.0
    clean.reset(seed=7)
    attacked.reset(seed=7)
    rng = np.random.default_rng(7)
    for _ in range(N_STEPS):
        a = _actions(clean, rng)
        o1, r1, te1, tr1, i1 = clean.step(a)
        o2, r2, te2, tr2, i2 = attacked.step(a)
        assert r1 == pytest.approx(r2)
        assert (te1, tr1) == (te2, tr2)
        np.testing.assert_allclose(i1["true_pos"], i2["true_pos"])
        assert not np.allclose(o1, o2)
        if te1 or tr1:
            break
    clean.close()
    attacked.close()


@pytest.mark.parametrize("name", ENVS)
def test_seeded_reset_is_reproducible(name: str) -> None:
    env = make_env(name, n_agents=2)
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    np.testing.assert_allclose(a, b)
    env.close()


# --------------------------------------------------------------------------- PyBullet only
PYBULLET = pytest.mark.skipif(
    importlib.util.find_spec("gym_pybullet_drones") is None, reason="gym-pybullet-drones not installed")


def _fly_to_target(env, obs: np.ndarray, steps: int = 240) -> dict:
    """Scripted VEL controller that steers each drone toward target using its OBSERVED position."""
    lay, info = env.layout, {}
    for _ in range(steps):
        err = obs[:, lay.extra["target_pos"]] - obs[:, lay.own_pos]
        obs, _, term, trunc, info = env.step(err / 0.3)  # 3-D velocity command, norm clipped by env
        if term or trunc:
            break
    return info


@PYBULLET
def test_scripted_controller_reaches_targets() -> None:
    """The VEL action makes the task solvable: a P-controller hovers at the targets without crashing."""
    env = make_env("pybullet", n_agents=2)
    obs, _ = env.reset(seed=0)
    info = _fly_to_target(env, obs)
    assert not info["crashed"]
    assert (info["pos_error"] < 0.1).all()
    env.close()


@PYBULLET
def test_gps_offset_moves_true_position() -> None:
    """Spoofing drone 0's GPS x by +0.3 m makes it physically settle ~0.3 m short in x.

    This is the mechanism the whole study relies on: observation attacks change the true
    trajectory through the policy, while the reward still sees the true state.
    """
    offset = 0.3
    env = make_env("pybullet", n_agents=2)

    def spoof(obs, info, t):
        obs = obs.copy()
        obs[0, env.layout.own_pos.start] += offset  # x of drone 0 only
        return obs

    env.obs_perturbation = spoof
    obs, _ = env.reset(seed=0)
    info = _fly_to_target(env, obs)
    dx = info["true_pos"][:, 0] - info["target_pos"][:, 0]
    assert dx[0] == pytest.approx(-offset, abs=0.07)
    assert abs(dx[1]) < 0.07, "unattacked drone must be unaffected"
    env.close()


@PYBULLET
@pytest.mark.parametrize("reward_type", ["exp", "upstream"])
def test_reward_types_match_formula(reward_type: str) -> None:
    env = make_env("pybullet", n_agents=2, reward_type=reward_type)
    env.reset(seed=0)
    _, r, _, _, info = env.step(np.zeros((2, env.act_dim), np.float32))
    d = info["pos_error"]
    expected = np.exp(-d / 0.3).sum() if reward_type == "exp" else np.maximum(0, 2 - d**4).sum()
    assert r == pytest.approx(expected, rel=1e-5)
    env.close()
