"""Per-drone chi-square innovation detector for GPS spoofing.

Each drone runs a small Kalman filter on its position: predict with the reported velocity
(``x_pred = x_est + v * dt``), compare with the reported GPS fix, and test the innovation

    nu = z - x_pred,     stat = nu^T S^-1 nu  ~  chi^2(pos_dim)   on clean data,

where ``S = P_pred + R``. This mirrors the innovation-gate idea of PX4/ArduPilot EKF checks.
With ``window = W > 1`` the statistic is the sum of the last W per-step statistics
(chi^2 with W * pos_dim dof), which is more sensitive to persistent ramp bias.

Sensor noise: the simulator's GPS and velocity are noise-free, which would make any
detector trivially perfect. The detector therefore adds its own measurement noise
(``sigma_pos`` on GPS, ``sigma_vel`` on velocity; seeded) to what the drone reports before
filtering, and assumes those values in ``R`` and ``Q``. The policy never sees this noise.
Values are a design choice (docs/attacks.md).

Threshold: calibrated on CLEAN rollouts so that a fraction ``far`` (default 1%) of clean
EPISODES raise any alarm (max over time and drones). A per-step 1% rate would alarm in
almost every 240-step episode, which is useless as a detector.

The detector is run offline on the trajectory the policy saw (reported positions and
velocities). It never changes the episode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class DetectorConfig:
    sigma_pos: float = 0.05  # m, GPS noise assumed (and injected) by the detector
    sigma_vel: float = 0.02  # m/s, velocity noise assumed (and injected)
    window: int = 1  # number of per-step statistics summed
    far: float = 0.01  # target false-alarm rate per clean episode


def innovation_stats(pos: np.ndarray, vel: np.ndarray, dt: float, cfg: DetectorConfig,
                     rng: np.random.Generator, draws: int = 1) -> np.ndarray:
    """Chi-square statistics, shape (draws, T, N); step 0 (filter init) is 0.

    ``pos``/``vel``: (T, N, d) reported GPS positions and velocities (physical units).
    Each draw uses independent detector noise, so one clean trajectory yields many
    calibration samples.
    """
    pos, vel = np.asarray(pos, np.float64), np.asarray(vel, np.float64)
    T = pos.shape[0]
    z = pos[None] + rng.normal(0.0, cfg.sigma_pos, (draws, *pos.shape))
    v = vel[None] + rng.normal(0.0, cfg.sigma_vel, (draws, *vel.shape))
    R, Q = cfg.sigma_pos**2, (cfg.sigma_vel * dt) ** 2
    stats = np.zeros((draws, T, pos.shape[1]))
    x, P = z[:, 0].copy(), R
    for t in range(1, T):
        x_pred, P_pred = x + v[:, t - 1] * dt, P + Q
        S = P_pred + R
        nu = z[:, t] - x_pred
        stats[:, t] = (nu**2).sum(-1) / S
        K = P_pred / S
        x, P = x_pred + K * nu, (1.0 - K) * P_pred
    if cfg.window > 1:
        c = np.cumsum(stats, axis=1)
        c[:, cfg.window:] = c[:, cfg.window:] - c[:, :-cfg.window].copy()
        stats = c
    return stats


def calibrate(trajectories: list[tuple[np.ndarray, np.ndarray]], dt: float, cfg: DetectorConfig,
              seed: int, draws: int = 20) -> dict[str, Any]:
    """Threshold = (1 - far) quantile of the per-episode max statistic on clean rollouts."""
    rng = np.random.default_rng(seed)
    maxima = []
    for pos, vel in trajectories:
        s = innovation_stats(pos, vel, dt, cfg, rng, draws)
        maxima.append(s[:, 1:].max(axis=(1, 2)))
    m = np.concatenate(maxima)
    return {"threshold": float(np.quantile(m, 1.0 - cfg.far)), "samples": int(m.size),
            "episodes": len(trajectories), "draws": draws, "dt": dt, **asdict(cfg)}


def first_alarm(stats: np.ndarray, threshold: float, start: int = 1) -> int:
    """First step >= ``start`` at which any drone's statistic exceeds the threshold, or -1."""
    hit = (stats[start:] > threshold).any(axis=1)
    idx = np.flatnonzero(hit)
    return int(idx[0] + start) if idx.size else -1


def detection_outcome(stats: np.ndarray, threshold: float, onset_step: int, dt: float) -> dict[str, Any]:
    """``stats``: (T, N) for one episode.

    ``false_alarm``: an alarm before the attack started. ``detected``: an alarm at or after
    onset. ``time_to_detect`` (s) is measured from onset (NaN if not detected).
    For clean episodes onset is 0, so ``detected`` is the false-alarm indicator.
    """
    pre = first_alarm(stats[: max(onset_step, 1)], threshold) if onset_step > 1 else -1
    post = first_alarm(stats, threshold, start=max(onset_step, 1))
    return {
        "false_alarm": float(pre >= 0),
        "detected": float(post >= 0),
        "time_to_detect": (post - onset_step) * dt if post >= 0 else float("nan"),
        "max_stat": float(stats[1:].max()) if stats.shape[0] > 1 else 0.0,
    }
