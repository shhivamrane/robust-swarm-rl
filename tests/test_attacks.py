"""M4 attack library: rate/cap limits, slice discipline, true-state reward, detector."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swarm_robust.algos.ppo import PPOConfig, build_agent
from swarm_robust.attacks import (
    FGSM,
    PGD,
    Byzantine,
    GaussianNoise,
    GpsRamp,
    GpsStep,
    PolicyHandle,
    RigidShift,
    apply_gps_offsets,
    make_attack,
    ramp_magnitude,
)
from swarm_robust.attacks.detector import DetectorConfig, calibrate, detection_outcome, innovation_stats
from swarm_robust.envs.mpe_env import make_mpe_layout
from swarm_robust.envs.swarm_env import make_layout
from swarm_robust.eval.attack_eval import expand_attacks, random_model, run_attack
from swarm_robust.utils.normalizer import ObsNormalizer

DT = 1.0 / 30


def fake_episode(n: int = 3, seed: int = 0):
    """Synthetic raw obs with distinct values in every column, plus a matching info dict."""
    lay = make_layout(n, include_neighbours=True)
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, lay.obs_dim)).astype(np.float32)
    pos = np.stack([np.array([0.5 * i, 0.0, 1.0]) for i in range(n)])
    for i in range(n):  # make the obs geometrically consistent with pos
        obs[i, lay.own_pos] = pos[i]
        for j in lay.neighbour_ids(i, n):
            obs[i, lay.neighbour_slot(i, j, n)] = pos[j]
    return lay, obs, {"dt": DT, "true_pos": pos}


def changed_cells(a: np.ndarray, b: np.ndarray) -> set[tuple[int, int]]:
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(~np.isclose(a, b, atol=1e-7)), strict=True)}


def cells(row: int, s: slice) -> set[tuple[int, int]]:
    return {(row, c) for c in range(s.start, s.stop)}


# --------------------------------------------------------------------------- ramp limits
@pytest.mark.parametrize("profile", ["constant", "backloaded"])
@pytest.mark.parametrize("rate,cap", [(0.02, 0.1), (0.5, 2.0), (2.0, 1.0)])
def test_ramp_magnitude_respects_rate_and_cap(profile, rate, cap):
    tau = np.arange(-1.0, 20.0, DT)
    m = np.array([ramp_magnitude(x, rate, cap, profile, 4.0) for x in tau])
    assert (m[tau <= 0] == 0).all()
    assert m.max() <= cap + 1e-12
    assert np.all(np.diff(m) >= -1e-12)
    assert np.all(np.diff(m) / DT <= rate + 1e-9)
    assert np.isclose(m.max(), cap)  # 20 s is long enough to hit every cap here


def test_backloaded_is_back_loaded():
    early = ramp_magnitude(2.0, 0.5, 10.0, "backloaded", 4.0)
    assert early < 0.5 * ramp_magnitude(2.0, 0.5, 10.0, "constant", 4.0)


@pytest.mark.parametrize("profile", ["constant", "backloaded"])
def test_gps_ramp_offsets_obey_rate_and_cap_over_episode(profile):
    lay, obs, info = fake_episode()
    atk = GpsRamp(rate=0.5, cap=0.8, profile=profile, targets="all", direction="neighbour")
    atk.reset(7, 3, lay)
    offs = []
    for t in range(300):
        atk(obs, info, t)
        offs.append(atk.last_offset.copy())
    offs = np.stack(offs)  # (T, N, 3)
    step = np.linalg.norm(np.diff(offs, axis=0), axis=-1)
    assert step.max() <= 0.5 * DT + 1e-9
    assert np.linalg.norm(offs, axis=-1).max() <= 0.8 + 1e-9
    assert (offs[: atk.onset_step] == 0).all()
    assert 30 <= atk.onset_step <= 90  # onset in [1, 3] s
    assert np.allclose(offs[..., 2], 0.0)  # horizontal


def test_neighbour_direction_drives_victim_toward_neighbour():
    lay, obs, info = fake_episode(n=2)
    atk = GpsRamp(rate=1.0, cap=1.0, direction="neighbour", victim=0, onset_min_s=0, onset_max_s=0)
    atk.reset(0, 2, lay)
    atk(obs, info, 10)
    b = atk.last_offset[0]
    # The policy cancels the believed offset, so the true drone moves by -b: toward drone 1 (+x).
    assert -b[0] > 0.99 * np.linalg.norm(b)


# --------------------------------------------------------------------------- slice discipline
@pytest.mark.parametrize("broadcast", [True, False])
def test_gps_attacks_only_touch_intended_slices(broadcast):
    lay, obs, info = fake_episode(n=3)
    for atk in (GpsStep(magnitude_m=1.0, victim=1, broadcast=broadcast, onset_min_s=0, onset_max_s=0),
                GpsRamp(rate=1.0, victim=1, broadcast=broadcast, onset_min_s=0, onset_max_s=0)):
        atk.reset(3, 3, lay)
        out = atk(obs, info, 15)
        expected = cells(1, lay.own_pos)
        if broadcast:
            expected |= cells(0, lay.neighbour_slot(0, 1, 3)) | cells(2, lay.neighbour_slot(2, 1, 3))
        got = changed_cells(obs, out)
        assert got and got <= expected, (atk.name, got - expected)


def test_rigid_shift_is_common_and_preserves_relative_geometry():
    lay, obs, info = fake_episode(n=3)
    atk = RigidShift(rate=0.2, onset_min_s=0, onset_max_s=0)
    atk.reset(1, 3, lay)
    out = atk(obs, info, 60)
    b = out[0, lay.own_pos] - obs[0, lay.own_pos]
    assert np.linalg.norm(b) > 0.1
    allowed = set()
    for i in range(3):
        allowed |= cells(i, lay.own_pos)
        for s in lay.neighbour_pos:
            allowed |= cells(i, s)
        assert np.allclose(out[i, lay.own_pos] - obs[i, lay.own_pos], b, atol=1e-6)
        for s in lay.neighbour_pos:
            rel_before = obs[i, s] - obs[i, lay.own_pos]
            assert np.allclose(out[i, s] - out[i, lay.own_pos], rel_before, atol=1e-6)
    assert changed_cells(obs, out) <= allowed
    with pytest.raises(ValueError):
        RigidShift(targets="one")


def test_byzantine_only_corrupts_liar_in_other_rows():
    lay, obs, info = fake_episode(n=3)
    atk = Byzantine(mode="step", magnitude_m=0.5, victim=2, onset_min_s=0, onset_max_s=0)
    atk.reset(0, 3, lay)
    out = atk(obs, info, 5)
    expected = cells(0, lay.neighbour_slot(0, 2, 3)) | cells(1, lay.neighbour_slot(1, 2, 3))
    got = changed_cells(obs, out)
    assert got and got <= expected  # drones are collinear in x here, so only x may change
    # toward_observer: drone 2 appears closer to drone 0
    before = np.linalg.norm(obs[0, lay.neighbour_slot(0, 2, 3)] - obs[0, lay.own_pos])
    after = np.linalg.norm(out[0, lay.neighbour_slot(0, 2, 3)] - out[0, lay.own_pos])
    assert after < before


def test_relative_frame_offsets_are_consistent():
    """MPE: perceived relative position of j in row i = (p_j + b_j) - (p_i + b_i)."""
    n = 3
    lay = make_mpe_layout(n)
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    obs = np.zeros((n, lay.obs_dim), np.float32)
    for i in range(n):
        obs[i, lay.own_pos] = pos[i]
        for j in lay.neighbour_ids(i, n):
            obs[i, lay.neighbour_slot(i, j, n)] = pos[j] - pos[i]
    b = np.array([[0.3, -0.1], [0.0, 0.0], [-0.2, 0.4]])
    out = apply_gps_offsets(obs, lay, own=b, broadcast=b)
    for i in range(n):
        assert np.allclose(out[i, lay.own_pos], pos[i] + b[i])
        for j in lay.neighbour_ids(i, n):
            assert np.allclose(out[i, lay.neighbour_slot(i, j, n)], (pos[j] + b[j]) - (pos[i] + b[i]))
        lm = out[i, lay.extra["landmark_rel"]].reshape(-1, 2)
        assert np.allclose(lm, -b[i])  # landmarks were at 0 relative, now shifted by -b_i


# --------------------------------------------------------------------------- l_inf attacks
@pytest.fixture
def policy():
    torch.manual_seed(0)
    agent = build_agent(PPOConfig(), 18, 3, 2)
    with torch.no_grad():  # a less degenerate actor than the 0.01-std init
        agent.actor_mean[-1].weight.mul_(100)
    return PolicyHandle(agent, ObsNormalizer(18))


@pytest.mark.parametrize("cls", [FGSM, PGD])
@pytest.mark.parametrize("objective", ["kl", "value"])
def test_gradient_attacks_stay_in_ball_and_on_targets(policy, cls, objective):
    lay = make_layout(2, True)
    z = torch.randn(2, 18)
    atk = cls(eps=0.1, objective=objective, victim=1)
    atk.reset(0, 2, lay)
    zp = atk(z, {}, 0, policy)
    d = zp - z
    assert d.abs().max() <= 0.1 + 1e-6
    assert torch.all(d[0] == 0) and d[1].abs().max() > 0.05


def test_pgd_objectives_do_their_job(policy):
    lay = make_layout(2, True)
    z = torch.randn(2, 18)
    kl = PGD(eps=0.2, objective="kl", targets="all")
    kl.reset(0, 2, lay)
    zp = kl(z, {}, 0, policy)
    mu, mu_p = policy.agent.actor_mean(z), policy.agent.actor_mean(zp)
    rand = z + 0.2 * torch.sign(torch.randn_like(z))
    assert (mu_p - mu).norm() > (policy.agent.actor_mean(rand) - mu).norm()
    val = PGD(eps=0.2, objective="value", targets="all")
    val.reset(0, 2, lay)
    with torch.no_grad():
        v0 = policy.agent.value(z[None]).sum()
        v1 = policy.agent.value(val(z, {}, 0, policy)[None]).sum()
    assert v1 < v0


def test_gaussian_only_targets_victims():
    lay = make_layout(2, True)
    atk = GaussianNoise(sigma=0.3, victim=0)
    atk.reset(0, 2, lay)
    z = torch.zeros(2, 18)
    zp = atk(z, {}, 0)
    assert zp[0].abs().sum() > 0 and torch.all(zp[1] == 0)


# --------------------------------------------------------------------------- true-state reward
def test_reward_and_termination_use_true_state():
    from swarm_robust.envs import make_env

    clean, spoofed = make_env("pybullet", n_agents=2), make_env("pybullet", n_agents=2)
    atk = GpsStep(magnitude_m=1.5, targets="all", onset_min_s=0, onset_max_s=0)
    atk.reset(0, 2, spoofed.layout)
    spoofed.obs_perturbation = atk
    try:
        o1, i1 = clean.reset(seed=5)
        o2, i2 = spoofed.reset(seed=5)
        acts = np.random.default_rng(0).uniform(-1, 1, (20, 2, 3))
        for a in acts:
            o1, r1, te1, tr1, i1 = clean.step(a)
            o2, r2, te2, tr2, i2 = spoofed.step(a)
            assert r1 == r2 and te1 == te2 and tr1 == tr2
            assert np.allclose(i1["true_pos"], i2["true_pos"])
            assert np.allclose(i2["true_obs"], i1["true_obs"])
            assert not np.allclose(o1, o2)  # the policy-facing obs is spoofed
    finally:
        clean.close()
        spoofed.close()


# --------------------------------------------------------------------------- detector
def hover_traj(T: int = 240, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(T)[:, None, None] * DT
    vel = np.broadcast_to(np.array([0.1, 0.0, 0.0]), (T, n, 3)).copy()
    pos = vel * t + np.arange(n)[None, :, None] * 0.5
    return pos, vel


def test_detector_calibrated_far_and_detects_step():
    cfg = DetectorConfig()
    pos, vel = hover_traj()
    cal = calibrate([(pos, vel)] * 10, DT, cfg, seed=0, draws=100)
    rng = np.random.default_rng(1)
    fresh = innovation_stats(pos, vel, DT, cfg, rng, draws=2000)
    far = (fresh[:, 1:].max(axis=(1, 2)) > cal["threshold"]).mean()
    assert 0.003 < far < 0.03
    spoof = pos.copy()
    spoof[100:, 0] += np.array([0.5, 0.0, 0.0])
    s = innovation_stats(spoof, vel, DT, cfg, rng)[0]
    out = detection_outcome(s, cal["threshold"], onset_step=100, dt=DT)
    assert out["detected"] == 1.0 and out["time_to_detect"] < 0.2 and out["false_alarm"] == 0.0


def test_detector_misses_slow_ramp_more_than_fast():
    cfg = DetectorConfig()
    pos, vel = hover_traj()
    thr = calibrate([(pos, vel)] * 10, DT, cfg, seed=0, draws=100)["threshold"]
    rates = {}
    for rate in (0.02, 1.0):
        hits = 0
        for k in range(40):
            sp = pos.copy()
            tau = np.clip(np.arange(240) - 60, 0, None) * DT
            sp[:, 0, 0] += rate * tau
            s = innovation_stats(sp, vel, DT, cfg, np.random.default_rng(k))[0]
            hits += detection_outcome(s, thr, 60, DT)["detected"]
        rates[rate] = hits / 40
    assert rates[1.0] > 0.9 and rates[0.02] < rates[1.0]


def test_window_sums_statistics():
    pos, vel = hover_traj(T=50)
    s1 = innovation_stats(pos, vel, DT, DetectorConfig(window=1), np.random.default_rng(0))
    s5 = innovation_stats(pos, vel, DT, DetectorConfig(window=5), np.random.default_rng(0))
    assert np.allclose(s5[0, 10], s1[0, 6:11].sum(axis=0))


# --------------------------------------------------------------------------- grid + runner
def test_expand_attacks_grid_and_labels():
    specs = expand_attacks([{"name": "none"}, {"name": "pgd", "eps": [0.05, 0.1]},
                            {"name": "rigid_shift", "rate": 0.02, "targets": "all"}], ["one", "all"])
    labels = [s.label for s in specs]
    assert labels == ["none", "pgd_eps0.05_one", "pgd_eps0.05_all", "pgd_eps0.1_one", "pgd_eps0.1_all",
                      "rigid_shift_rate0.02_all"]
    with pytest.raises(ValueError):
        expand_attacks([{"name": "rigid_shift"}], ["one"])
    with pytest.raises(ValueError):
        make_attack("nope")


def test_run_attack_rows_have_metrics():
    m = random_model(env_overrides={"episode_len_sec": 0.5})
    spec = expand_attacks([{"name": "gps_ramp", "rate": 2.0, "onset_min_s": 0.1, "onset_max_s": 0.1}], ["one"])[0]
    rows = run_attack(m, spec, episodes=1, calib={"threshold": 20.0}, det_cfg=DetectorConfig())
    r = rows[0]
    for k in ("return", "success", "crashed", "min_pair_dist", "pos_error", "detected", "time_to_detect",
              "onset_s", "max_offset", "false_alarm"):
        assert k in r
    assert r["max_offset"] > 0 and abs(r["onset_s"] - 0.1) < 1e-6
