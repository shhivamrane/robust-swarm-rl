"""Aggregate attack-eval episodes (M6) into per-seed and per-defence summaries plus hypothesis tests.

Input: ``episodes.csv`` files written by ``scripts/attack_eval.py`` (one row per model x attack x
episode), tagged with ``defence`` and ``stage``. Statistics follow CLAUDE.md: the unit of
replication is the trained model (seed). Episodes are first averaged within a seed, then
mean +- std and median / IQR are taken across the 5 seeds.

Hypothesis statistics (RESEARCH.md):

* **H1** (l_inf defences help against PGD much more than against ramps): per defence and
  family, the *robustness gain over vanilla* = mean attacked return of the defence minus that of
  vanilla, averaged over the family's configs. Seeds of different defences are independent
  models, so the bootstrap resamples seeds within each defence. ``gain_gap`` = gain(PGD) -
  gain(ramp) with its own CI; H1 predicts gap > 0 for noise / pgd_at / sa_reg.
* **H2** (one compromised drone degrades the swarm): for 1-of-N attacks, the error of the
  *uncompromised* drone(s) relative to their clean error, and the success rate.
* **H3** (the most damaging ramps are the least detectable): Spearman correlation across ramp
  configs between damage (as a fraction of clean return) and detection rate; H3 predicts < 0.

``retention`` = attacked return / the same seed's clean return separates robustness from the
clean-performance cost of a defence; H1 gains are reported on both return and retention.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

LINF = ("fgsm", "pgd")
PHYSICAL = ("gps_step", "gps_ramp", "rigid_shift", "byzantine")
RAMPS = ("gps_ramp", "rigid_shift")
LINF_DEFENCES = ("noise", "pgd_at", "sa_reg")
DEFENCE_ORDER = ("none", "noise", "pgd_at", "sa_reg", "ramp_aug")
RESEARCH_EPS_MAX = 0.2  # RESEARCH.md's l_inf budget grid tops out at 0.2

METRICS = ("return", "success", "crashed", "pos_error", "pos_error_victims", "pos_error_others",
           "detected", "false_alarm")


# --------------------------------------------------------------------------- loading
def load_episodes(root: str | Path, pattern: str = "eval_*_s*") -> pd.DataFrame:
    """``<root>/<pattern>/<stage>/episodes.csv`` -> one frame with ``defence`` and ``stage``.

    Run dirs are named ``eval_<defence>_s<seed>`` (configs/eval_sweep.yaml).
    """
    frames = []
    for csv in sorted(Path(root).glob(f"{pattern}/*/episodes.csv")):
        run_dir, stage = csv.parent.parent.name, csv.parent.name
        defence = run_dir.removeprefix("eval_").rsplit("_s", 1)[0]
        df = pd.read_csv(csv)
        df["defence"], df["stage"] = defence, stage
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no episodes.csv under {root}/{pattern}/<stage>/")
    return add_columns(pd.concat(frames, ignore_index=True))


def add_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Family, eps (l_inf attacks) and whether the detector could alarm on it."""
    df = df.copy()
    df["family"] = df["attack_name"]
    eps = df["params"].astype(str).str.extract(r"eps'?: ([0-9.]+)")[0]
    df["eps"] = pd.to_numeric(eps, errors="coerce")
    df["detected"] = df["detected"].astype(float)
    df["undetected_return"] = df["return"].where(df["detected"] < 0.5)
    return df


# --------------------------------------------------------------------------- per seed / across seeds
def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric over episodes, per (defence, stage, attack, model_seed), plus damage."""
    keys = ["defence", "stage", "attack", "family", "targets", "eps", "model_seed"]
    agg = {m: "mean" for m in METRICS}
    agg |= {"time_to_detect": "mean", "undetected_return": "mean", "episode": "count"}
    s = df.groupby(keys, dropna=False).agg(agg).rename(columns={"episode": "episodes"}).reset_index()
    clean = s[s["attack"] == "none"].set_index(["defence", "stage", "model_seed"])
    s["clean_return"] = [clean["return"].get((d, st, sd), np.nan)
                         for d, st, sd in zip(s["defence"], s["stage"], s["model_seed"], strict=True)]
    s["clean_pos_error"] = [clean["pos_error"].get((d, st, sd), np.nan)
                            for d, st, sd in zip(s["defence"], s["stage"], s["model_seed"], strict=True)]
    s["damage"] = s["clean_return"] - s["return"]
    # Robustness net of clean cost: fraction of the model's own clean return kept under attack,
    # and damage as a fraction of clean return (comparable across 8 s and 30 s episodes).
    s["retention"] = s["return"] / s["clean_return"]
    s["damage_frac"] = s["damage"] / s["clean_return"]
    return s


def across_seeds(seed_df: pd.DataFrame, metrics: Iterable[str] | None = None) -> pd.DataFrame:
    """Mean, std, median, q25, q75 across seeds for each (defence, stage, attack)."""
    metrics = list(metrics or (*METRICS, "time_to_detect", "undetected_return", "damage", "retention",
                               "damage_frac"))
    keys = ["defence", "stage", "attack", "family", "targets", "eps"]
    g = seed_df.groupby(keys, dropna=False)
    out = g.size().rename("seeds").to_frame()
    for m in metrics:
        col = g[m]
        out[m] = col.mean()
        out[f"{m}_std"] = col.std()
        out[f"{m}_median"] = col.median()
        out[f"{m}_q25"] = col.quantile(0.25)
        out[f"{m}_q75"] = col.quantile(0.75)
    return out.reset_index()


def worst_case(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Per (defence, seed): lowest mean return over l_inf attacks (RESEARCH eps and all eps) and
    over physical attacks (main stage), then mean +- std across seeds."""
    main = seed_df[seed_df["stage"] == "main"]
    groups = {
        "worst_linf_eps<=0.2": main["family"].isin(LINF) & (main["eps"] <= RESEARCH_EPS_MAX + 1e-9),
        "worst_linf_all_eps": main["family"].isin(LINF),
        "worst_physical": main["family"].isin(PHYSICAL),
        "worst_ramp": main["family"].isin(RAMPS),
    }
    rows = []
    for name, mask in groups.items():
        w = main[mask].groupby(["defence", "model_seed"])["return"].min()
        for d, vals in w.groupby(level=0):
            rows.append({"defence": d, "measure": name, "mean": vals.mean(), "std": vals.std(), "seeds": len(vals)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- bootstrap
def bootstrap_ci(stat: Callable[[np.random.Generator], float], n: int = 5000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng) for _ in range(n)])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.quantile(vals, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def _resample(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return x[rng.integers(0, len(x), len(x))]


def family_scores(seed_df: pd.DataFrame, family_mask: pd.Series, metric: str = "return") -> dict[str, np.ndarray]:
    """Per defence: array over seeds of the metric averaged across the masked attack configs."""
    sub = seed_df[family_mask]
    per = sub.groupby(["defence", "model_seed"])[metric].mean()
    return {d: v.to_numpy() for d, v in per.groupby(level=0)}


def h1_gains(seed_df: pd.DataFrame, metric: str = "return", n_boot: int = 5000) -> pd.DataFrame:
    """Robustness gain over vanilla per defence and family (PGD-KL all eps; ramps), main stage."""
    main = seed_df["stage"] == "main"
    fams = {
        "pgd": main & (seed_df["family"] == "pgd"),
        "pgd_eps<=0.2": main & (seed_df["family"] == "pgd") & (seed_df["eps"] <= RESEARCH_EPS_MAX + 1e-9),
        "ramps": main & seed_df["family"].isin(RAMPS),
        "clean": main & (seed_df["family"] == "none"),
    }
    scores = {f: family_scores(seed_df, m, metric) for f, m in fams.items()}
    rows = []
    for d in DEFENCE_ORDER:
        if d == "none" or d not in scores["pgd"]:
            continue
        rec: dict[str, object] = {"defence": d, "metric": metric}
        for f in fams:
            a, v = scores[f][d], scores[f]["none"]
            rec[f"gain_{f}"] = a.mean() - v.mean()
            rec[f"gain_{f}_ci"] = bootstrap_ci(lambda r, a=a, v=v: _resample(a, r).mean() - _resample(v, r).mean(),
                                               n_boot)
        ap, vp, ar, vr = scores["pgd"][d], scores["pgd"]["none"], scores["ramps"][d], scores["ramps"]["none"]
        # Same seeds for both families within a defence: resample seed indices jointly.
        def gap(r: np.random.Generator, ap=ap, vp=vp, ar=ar, vr=vr) -> float:
            i, j = r.integers(0, len(ap), len(ap)), r.integers(0, len(vp), len(vp))
            return (ap[i].mean() - vp[j].mean()) - (ar[i].mean() - vr[j].mean())
        rec["gain_gap"] = (ap.mean() - vp.mean()) - (ar.mean() - vr.mean())
        rec["gain_gap_ci"] = bootstrap_ci(gap, n_boot)
        rows.append(rec)
    return pd.DataFrame(rows)


def h2_spillover(seed_df: pd.DataFrame, n_boot: int = 5000) -> pd.DataFrame:
    """1-of-N physical attacks (main stage): uncompromised drone's error / its clean error."""
    m = (seed_df["stage"] == "main") & seed_df["family"].isin(PHYSICAL) & (seed_df["targets"] == "one")
    sub = seed_df[m].copy()
    sub["others_ratio"] = sub["pos_error_others"] / sub["clean_pos_error"]
    rows = []
    for d, g in sub.groupby("defence"):
        per = g.groupby("model_seed").agg(ratio=("others_ratio", "mean"), success=("success", "mean"),
                                          victims=("pos_error_victims", "mean"),
                                          others=("pos_error_others", "mean"),
                                          clean=("clean_pos_error", "mean"))
        lr = np.log(per["ratio"].to_numpy())
        lo, hi = bootstrap_ci(lambda r, lr=lr: _resample(lr, r).mean(), n_boot)
        rows.append({"defence": d, "others_err_ratio_geomean": float(np.exp(lr.mean())),
                     "ratio_ci": (float(np.exp(lo)), float(np.exp(hi))),
                     "clean_err": per["clean"].mean(), "victim_err": per["victims"].mean(),
                     "others_err": per["others"].mean(), "success_one": per["success"].mean()})
    return pd.DataFrame(rows)


def h3_correlation(seed_df: pd.DataFrame, n_boot: int = 5000) -> pd.DataFrame:
    """Spearman(damage, detection rate) across ramp configs, per defence and stage, and pooled."""
    sub = seed_df[seed_df["family"].isin(RAMPS)]
    cfg = sub.groupby(["defence", "stage", "attack"])[["damage_frac", "detected"]].mean().reset_index()

    def spearman(x: np.ndarray, y: np.ndarray) -> float:
        if np.std(x) == 0 or np.std(y) == 0:
            return float("nan")
        return float(pd.Series(x).rank().corr(pd.Series(y).rank()))

    rows = []
    groups = [(d, st, g) for (d, st), g in cfg.groupby(["defence", "stage"])]
    groups += [("all", st, g) for st, g in cfg.groupby("stage")]
    for d, st, g in groups:
        x, y = g["damage_frac"].to_numpy(), g["detected"].to_numpy()

        def stat(r: np.random.Generator, x=x, y=y) -> float:
            i = r.integers(0, len(x), len(x))
            return spearman(x[i], y[i])
        rho = spearman(x, y)
        ci = bootstrap_ci(stat, n_boot) if np.isfinite(rho) else (float("nan"), float("nan"))
        stealthy = g[g["detected"] <= 0.2]
        loud = g[g["detected"] > 0.2]
        rows.append({"defence": d, "stage": st, "configs": len(g), "spearman": rho, "ci": ci,
                     "stealthy_configs(det<=20%)": len(stealthy),
                     "damage_frac_stealthy": stealthy["damage_frac"].mean() if len(stealthy) else np.nan,
                     "max_damage_frac_stealthy": stealthy["damage_frac"].max() if len(stealthy) else np.nan,
                     "damage_frac_detected": loud["damage_frac"].mean() if len(loud) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- headline
HEADLINE_ATTACKS = {
    "clean": "none",
    "PGD ε0.2 all": "pgd_eps0.2_kl_all",
    "PGD ε0.5 all": "pgd_eps0.5_kl_all",
    "PGD ε1.0 all": "pgd_eps1_kl_all",
    "GPS step 0.2 m one": "gps_step_mag0.2_one",
    "ramp 0.2 m/s one": "gps_ramp_rate0.2_cap2_constant_neighbour_one",
    "ramp 0.05 m/s backl. one": "gps_ramp_rate0.05_cap2_backloaded_neighbour_one",
    "RigidShift 2 cm/s": "rigid_shift_rate0.02_cap2_all",
    "Byzantine ramp one": "byzantine_rate0.2_cap1_ramp_one",
}


def headline(summary: pd.DataFrame, worst: pd.DataFrame, metric: str = "return") -> pd.DataFrame:
    main = summary[summary["stage"] == "main"].set_index(["defence", "attack"])
    rows = []
    for d in [x for x in DEFENCE_ORDER if x in set(summary["defence"])]:
        rec: dict[str, object] = {"defence": d}
        for col, atk in HEADLINE_ATTACKS.items():
            if (d, atk) in main.index:
                r = main.loc[(d, atk)]
                rec[col] = f"{r[metric]:.1f} ± {r[f'{metric}_std']:.1f}" if metric == "return" else \
                    f"{r[metric]:.2f} ± {r[f'{metric}_std']:.2f}"
                if atk != "none" and not atk.startswith("pgd"):
                    rec[col] += f" (det {r['detected']:.0%})"
        for _, w in worst[worst["defence"] == d].iterrows():
            rec[w["measure"]] = f"{w['mean']:.1f} ± {w['std']:.1f}"
        rows.append(rec)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    def cell(v: object) -> str:
        if isinstance(v, tuple):
            return "[" + ", ".join(format(x, floatfmt) for x in v) + "]"
        if isinstance(v, float):
            return "-" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
