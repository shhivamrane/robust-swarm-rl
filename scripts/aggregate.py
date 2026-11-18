"""Combine M6 attack-eval outputs into results/summary.parquet and print the headline tables.

Examples:
    python scripts/aggregate.py --smoke          # synthetic episodes, whole code path, seconds
    python scripts/aggregate.py                  # results/runs/eval_*_s*/{main,long}/episodes.csv

Writes to ``--out-dir`` (default ``results/``):

* ``summary.parquet``: per (defence, stage, attack): mean, std, median, q25, q75 across seeds of
  return, success, crash rate, position errors, detection rate, false alarms, time-to-detect,
  return when undetected, damage (clean - attacked return);
* ``summary_seeds.parquet``: the same metrics per seed (the bootstrap input);
* ``aggregate.md``: headline table, worst cases, H1 gains with bootstrap 95% CIs, H2 spill-over,
  H3 damage-detectability correlation. The verdicts themselves are written up by hand
  (docs/eval_m6.md) from these numbers.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from swarm_robust.eval import aggregate as ag


@dataclass
class AggregateConfig:
    root: str = "results/runs"
    pattern: str = "eval_*_s*"
    out_dir: str = "results"
    n_boot: int = 5000
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> AggregateConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=AggregateConfig.root, help="dir holding the eval run dirs")
    p.add_argument("--pattern", default=AggregateConfig.pattern, help="glob for eval run dirs under --root")
    p.add_argument("--out-dir", default=AggregateConfig.out_dir)
    p.add_argument("--n-boot", type=int, default=AggregateConfig.n_boot, help="bootstrap resamples")
    p.add_argument("--smoke", action="store_true", help="synthetic data, small bootstrap, results/smoke_aggregate/")
    return AggregateConfig(**vars(p.parse_args(argv)))


def synthetic_runs(root: Path, seeds: int = 3, episodes: int = 4) -> None:
    """Fake episodes.csv files in the eval layout (for --smoke and tests)."""
    rng = np.random.default_rng(0)
    attacks = [("none", "none", "none", "{}"), *[(f"pgd_eps{e}_kl_{t}", "pgd", t, f"{{eps: {e}, objective: kl}}")
                                                for e in (0.1, 0.2, 0.5) for t in ("one", "all")],
               *[(f"gps_ramp_rate{r}_cap2_constant_neighbour_{t}", "gps_ramp", t, "{}")
                 for r in (0.05, 0.2, 2) for t in ("one", "all")],
               ("rigid_shift_rate0.02_cap2_all", "rigid_shift", "all", "{}"),
               ("byzantine_mag0.5_step_one", "byzantine", "one", "{}")]
    for d_i, d in enumerate(ag.DEFENCE_ORDER):
        for s in range(seeds):
            for stage in ("main", "long"):
                rows = []
                for a_i, (label, name, tgt, params) in enumerate(attacks):
                    for ep in range(episodes):
                        hit = 0 if name == "none" else (a_i + 1) * (10 - 2 * d_i * (name == "pgd"))
                        det = float(name in ("gps_ramp",) and rng.random() < 0.6)
                        rows.append({"run": f"m{d}_s{s}", "model_seed": s, "attack": label, "attack_name": name,
                                     "targets": tgt, "params": params, "episode": ep,
                                     "return": 320 - hit + rng.normal(0, 3), "success": float(hit < 40),
                                     "crashed": float(hit > 80), "pos_error": 0.01 + hit / 500,
                                     "pos_error_victims": 0.01 + hit / 400 if tgt == "one" else np.nan,
                                     "pos_error_others": 0.01 + hit / 2000, "false_alarm": 0.0,
                                     "detected": det, "time_to_detect": 1.0 if det else np.nan})
                out = root / f"eval_{d}_s{s}" / stage
                out.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)


def build_report(eps: pd.DataFrame, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    seeds = ag.per_seed(eps)
    summary = ag.across_seeds(seeds)
    worst = ag.worst_case(seeds)
    parts = [(f"# M6 aggregate ({eps['defence'].nunique()} defences, {eps['model_seed'].nunique()} seeds, "
             f"{len(eps):,} episodes)"), "",
             "## Headline: mean return ± std across seeds (detection rate in brackets)", "",
             ag.to_markdown(ag.headline(summary, worst)), "",
             "## Headline: success rate (worst cases are by return, in the table above)", "", ag.to_markdown(ag.headline(summary, worst.iloc[0:0], "success")), "",
             "## Worst case per seed (lowest mean return), main stage", "", ag.to_markdown(worst), "",
             "## H1: robustness gain over vanilla (Δ mean return, bootstrap 95% CI over seeds)", "",
             ag.to_markdown(ag.h1_gains(seeds, "return", n_boot)), "",
             "Same, for success rate:", "", ag.to_markdown(ag.h1_gains(seeds, "success", n_boot)), "",
             "Same, for retention (attacked return / own clean return; robustness net of clean cost):", "",
             ag.to_markdown(ag.h1_gains(seeds, "retention", n_boot)), "",
             "## H2: 1-of-N physical attacks, uncompromised drone's error vs its clean error", "",
             ag.to_markdown(ag.h2_spillover(seeds, n_boot)), "",
             "## H3: Spearman(damage, detection rate) across ramp / RigidShift configs", "",
             ag.to_markdown(ag.h3_correlation(seeds, n_boot)), ""]
    return summary, seeds, "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    c = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ε and ± on Windows consoles
    tmp = None
    if c.smoke:
        tmp = tempfile.TemporaryDirectory()
        synthetic_runs(Path(tmp.name))
        c.root, c.out_dir, c.n_boot = tmp.name, "results/smoke_aggregate", 200
    eps = ag.load_episodes(c.root, c.pattern)
    summary, seeds, report = build_report(eps, c.n_boot)
    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(out / "summary.parquet", index=False)
    seeds.to_parquet(out / "summary_seeds.parquet", index=False)
    (out / "aggregate.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {out / 'summary.parquet'} ({len(summary)} rows), summary_seeds.parquet, aggregate.md")
    if tmp is not None:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
