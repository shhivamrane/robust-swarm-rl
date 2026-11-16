"""Evaluate trained policies under a grid of attacks (damage + detectability).

Examples:
    python scripts/attack_eval.py --smoke                                   # < 2 min, random policy
    python scripts/attack_eval.py --runs results/runs/baseline_pybullet_n2_none_s0 --episodes 5
    python scripts/attack_eval.py --runs results/runs/baseline_pybullet_n2_none_s* \\
        --attacks configs/attacks_m4.yaml --episodes 20 --name m4_vanilla

For each model the detector is first calibrated on clean rollouts (1% false alarms per
episode), then every attack in the grid runs ``--episodes`` episodes on the same env seeds.
Outputs in ``results/attack_eval/<name>/``:

* ``episodes.csv``: one row per (model, attack, episode): return, success, crashed, collision,
  min_pair_dist, pos_error (all / victims / others), onset_s, time_to_crash, max_offset,
  detected, false_alarm, time_to_detect, max_stat;
* ``summary.csv`` and ``summary.md``: per attack, mean ± std across models (seeds);
* ``calibration.json``: detector threshold per model; ``config.json``: this run's settings.

Jobs (model x attack) run in parallel worker processes (``--workers``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pandas as pd

from swarm_robust.attacks.detector import DetectorConfig
from swarm_robust.eval.attack_eval import (
    AttackSpec,
    Model,
    calibrate_detector,
    load_attack_grid,
    load_model,
    random_model,
    run_attack,
    summarise,
)
from swarm_robust.utils.config import add_dataclass_args, from_args
from swarm_robust.utils.seeding import set_seed

RANDOM = "random"  # --runs value meaning "untrained policy" (smoke tests)
MAX_AUTO_WORKERS = 6  # each worker holds torch + PyBullet (~300-400 MB)


@dataclass
class AttackEvalConfig:
    runs: list[str] = field(default_factory=list, metadata={"help": "run dirs / checkpoints, or 'random'"})
    attacks: str = field(default="configs/attacks_m4.yaml", metadata={"help": "attack grid YAML"})
    only: list[str] = field(default_factory=list, metadata={"help": "only attack labels containing one of these"})
    episodes: int = 20
    calib_episodes: int = 30
    calib_draws: int = 20
    deterministic: bool = True
    env_kwargs: str = field(default="{}", metadata={"help": "JSON env overrides, e.g. {\"episode_len_sec\": 20}"})
    sigma_pos: float = DetectorConfig.sigma_pos
    sigma_vel: float = DetectorConfig.sigma_vel
    window: int = DetectorConfig.window
    far: float = DetectorConfig.far
    workers: int = field(default=0, metadata={"help": "0 = min(jobs, cpu_count - 1, 6)"})
    out_root: str = "results/attack_eval"
    name: str = "attack_eval"
    smoke: bool = field(default=False, metadata={"help": "tiny run (< 2 min) of the whole code path"})


def apply_smoke(c: AttackEvalConfig, explicit: set[str]) -> None:
    defaults = {"episodes": 1, "calib_episodes": 2, "calib_draws": 5, "attacks": "configs/attacks_smoke.yaml",
                "name": "smoke", "env_kwargs": json.dumps({"episode_len_sec": 2.0}), "workers": 2}
    for k, v in defaults.items():
        if k not in explicit:
            setattr(c, k, v)
    if not c.runs:
        c.runs = [RANDOM]


def parse_args(argv: list[str] | None = None) -> AttackEvalConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataclass_args(p, AttackEvalConfig)
    ns = p.parse_args(argv)
    c = from_args(AttackEvalConfig, ns)
    if c.smoke:
        apply_smoke(c, {k for k, v in vars(ns).items() if v != p.get_default(k)})
    if not c.runs:
        p.error("--runs is required (or use --smoke)")
    return c


def get_model(path: str, env_overrides: dict[str, Any]) -> Model:
    return random_model(env_overrides=env_overrides) if path == RANDOM else load_model(path, env_overrides)


# Worker entry points (top-level so they pickle under spawn). Each process loads its model.
def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _calib_job(path: str, env_overrides: dict[str, Any], c: AttackEvalConfig) -> tuple[str, dict[str, Any]]:
    m = get_model(path, env_overrides)
    det = DetectorConfig(c.sigma_pos, c.sigma_vel, c.window, c.far)
    return path, {"run": m.name, **calibrate_detector(m, c.calib_episodes, c.calib_draws, det)}


def _attack_job(path: str, env_overrides: dict[str, Any], spec: AttackSpec, calib: dict[str, Any],
                c: AttackEvalConfig) -> list[dict[str, Any]]:
    m = get_model(path, env_overrides)
    det = DetectorConfig(c.sigma_pos, c.sigma_vel, c.window, c.far)
    return run_attack(m, spec, c.episodes, calib, det, c.deterministic)


def fmt(mean: float, std: float, digits: int = 2) -> str:
    if math.isnan(mean):
        return "-"
    return f"{mean:.{digits}f}" if math.isnan(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def markdown_table(summary: list[dict[str, Any]]) -> str:
    head = ("| attack | return | success | crash | pos err (m) | others' err (m) | detected | "
            "median TTD (s) |\n|---|---|---|---|---|---|---|---|")
    lines = [head]
    for s in summary:
        lines.append(
            f"| {s['attack']} | {fmt(s['return'], s['return_std'], 1)} | {fmt(s['success'], s['success_std'])} | "
            f"{fmt(s['crashed'], s['crashed_std'])} | {fmt(s['pos_error'], s['pos_error_std'], 3)} | "
            f"{fmt(s['pos_error_others'], s['pos_error_others_std'], 3)} | "
            f"{fmt(s['detected'], s['detected_std'])} | {fmt(s['time_to_detect_median'], math.nan)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    c = parse_args(argv)
    set_seed(0)
    env_overrides = json.loads(c.env_kwargs)
    grid = load_attack_grid(c.attacks)
    if c.only:
        grid = [g for g in grid if any(o in g.label for o in c.only)]
    out = Path(c.out_root) / c.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(c), indent=2))
    n_jobs = len(c.runs) * len(grid)
    workers = c.workers or max(1, min(n_jobs, (os.cpu_count() or 2) - 1, MAX_AUTO_WORKERS))
    print(f"{len(c.runs)} model(s) x {len(grid)} attack configs x {c.episodes} episodes "
          f"= {n_jobs * c.episodes} episodes on {workers} workers -> {out}")
    # One BLAS/OpenMP thread per worker: many workers x full thread pools exhausts memory
    # (OpenBLAS "memory allocation failed"). Children inherit these at spawn.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    ctx = get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker) as pool:
        calibs = dict(f.result() for f in as_completed(
            [pool.submit(_calib_job, r, env_overrides, c) for r in c.runs]))
        (out / "calibration.json").write_text(json.dumps(calibs, indent=2))
        for cal in calibs.values():
            print(f"  detector threshold {cal['threshold']:.2f} for {cal['run']} "
                  f"({cal['samples']} clean samples, FAR {c.far:.0%}/episode)")
        futs = [pool.submit(_attack_job, r, env_overrides, g, calibs[r], c) for r in c.runs for g in grid]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if i % max(1, len(futs) // 10) == 0 or i == len(futs):
                pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)
                print(f"  [{time.time() - t0:6.0f}s] {i}/{len(futs)} jobs done")
    order = [g.label for g in grid]
    rows.sort(key=lambda r: (order.index(r["attack"]), r["run"], r["episode"]))
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)
    summary = summarise(rows, order)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    table = markdown_table(summary)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"done in {time.time() - t0:.0f} s; outputs in {out}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
