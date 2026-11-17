"""M6 aggregation: loading the eval layout, per-seed stats, bootstrap, hypothesis tables, --smoke."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from swarm_robust.eval import aggregate as ag

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aggregate as agg_script


def test_load_per_seed_and_across_seeds(tmp_path) -> None:
    agg_script.synthetic_runs(tmp_path, seeds=3, episodes=2)
    eps = ag.load_episodes(tmp_path)
    assert set(eps["defence"]) == set(ag.DEFENCE_ORDER) and set(eps["stage"]) == {"main", "long"}
    assert eps.loc[eps["attack"] == "pgd_eps0.5_kl_all", "eps"].eq(0.5).all()
    seeds = ag.per_seed(eps)
    assert (seeds["episodes"] == 2).all()
    clean = seeds[seeds["attack"] == "none"]
    assert np.allclose(clean["damage"], 0)  # damage is relative to the same seed's clean return
    summ = ag.across_seeds(seeds)
    row = summ[(summ["defence"] == "none") & (summ["stage"] == "main") & (summ["attack"] == "none")].iloc[0]
    vals = seeds[(seeds["defence"] == "none") & (seeds["stage"] == "main") & (seeds["attack"] == "none")]["return"]
    assert row["seeds"] == 3 and np.isclose(row["return"], vals.mean()) and np.isclose(row["return_std"], vals.std())


def test_bootstrap_ci_covers_mean() -> None:
    x = np.random.default_rng(0).normal(5, 1, 50)
    lo, hi = ag.bootstrap_ci(lambda r: x[r.integers(0, 50, 50)].mean(), n=500)
    assert lo < 5 < hi and hi - lo < 1


def test_h1_gain_sign_and_worst_case(tmp_path) -> None:
    agg_script.synthetic_runs(tmp_path, seeds=3, episodes=2)
    seeds = ag.per_seed(ag.load_episodes(tmp_path))
    h1 = ag.h1_gains(seeds, n_boot=200).set_index("defence")
    # synthetic data: defences help on PGD only -> positive gain gap with a CI above 0
    assert (h1["gain_gap"] > 0).all() and all(ci[0] > 0 for ci in h1["gain_gap_ci"])
    worst = ag.worst_case(seeds)
    assert set(worst["measure"]) == {"worst_linf_eps<=0.2", "worst_linf_all_eps", "worst_physical", "worst_ramp"}
    w = worst.set_index(["defence", "measure"])
    assert w.loc[("none", "worst_linf_all_eps"), "mean"] <= w.loc[("none", "worst_linf_eps<=0.2"), "mean"]


def test_smoke_writes_outputs() -> None:
    assert agg_script.main(["--smoke"]) == 0
    out = Path("results/smoke_aggregate")
    assert isinstance(pd.read_parquet(out / "summary.parquet"), pd.DataFrame)
    assert "H3" in (out / "aggregate.md").read_text(encoding="utf-8")
