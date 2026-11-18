"""M7 figures from the M6 eval sweep (results/summary_seeds.parquet) and training logs.

Examples:
    python scripts/make_figures.py --smoke     # synthetic data -> results/smoke_figures/, seconds
    python scripts/make_figures.py             # -> figures/*.pdf + *.png

Every figure uses the same colour, marker and line style per defence (vanilla is neutral grey;
the four hues pass the colour-blind validator, and markers/line styles are a second cue).
Error bars and bands are bootstrap 95% CIs of the mean over the 5 training seeds.

Figures:
1. fig1_pgd_eps        retention + success vs PGD eps (RESEARCH.md budget shaded)
2. fig2_ramp_rate      success + retention vs GPS ramp rate (8 s grid and 30 s grid)
   fig2b_ramp_heatmap  retention over rate x cap, per defence (8 s grid)
3. fig3_worst_case     worst-case l_inf vs worst-case physical, per defence
4. fig4_one_vs_all     1-of-N vs all-N compromise, plus the H2 spill-over ratio
5. fig5_detectability  damage vs detection rate, one point per (defence, attack config)
6. fig6_training       training curves per defence (episode return / success)
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swarm_robust.eval import aggregate as ag

DEFENCES = ag.DEFENCE_ORDER
LABEL = {"none": "vanilla", "noise": "noise aug.", "pgd_at": "PGD-AT", "sa_reg": "SA-reg", "ramp_aug": "ramp aug."}
# Vanilla = neutral reference; hues validated (dataviz validate_palette.js, all pairs, light).
COLOUR = {"none": "#4a4a4a", "noise": "#2a78d6", "pgd_at": "#e34948", "sa_reg": "#1baf7a", "ramp_aug": "#eda100"}
MARKER = {"none": "o", "noise": "s", "pgd_at": "^", "sa_reg": "D", "ramp_aug": "v"}
LINE = {"none": "-", "noise": "--", "pgd_at": "-.", "sa_reg": ":", "ramp_aug": (0, (5, 1, 1, 1, 1, 1))}
FAMILY_MARKER = {"fgsm": "x", "pgd": "+", "gaussian": ".", "gps_step": "s", "gps_ramp": "o",
                 "rigid_shift": "^", "byzantine": "D"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e0"
DPI = {"png": 200}  # --smoke lowers it
RATE_CAP = re.compile(r"rate([0-9.]+)_cap([0-9.]+)")


@dataclass
class FigureConfig:
    seeds_file: str = "results/summary_seeds.parquet"
    runs_root: str = "results/runs"
    out_dir: str = "figures"
    n_boot: int = 2000
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> FigureConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds-file", default=FigureConfig.seeds_file, help="per-seed table from aggregate.py")
    p.add_argument("--runs-root", default=FigureConfig.runs_root, help="training run dirs (progress.csv)")
    p.add_argument("--out-dir", default=FigureConfig.out_dir)
    p.add_argument("--n-boot", type=int, default=FigureConfig.n_boot)
    p.add_argument("--smoke", action="store_true", help="synthetic data -> results/smoke_figures/")
    return FigureConfig(**vars(p.parse_args(argv)))


# --------------------------------------------------------------------------- style + stats
def set_style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 5.5, "figure.dpi": 150, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def mean_ci(x: np.ndarray, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap 95% CI over seeds (NaNs dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def series(df: pd.DataFrame, x: str, metric: str, n_boot: int) -> pd.DataFrame:
    """Per x value: mean + CI over seeds of ``metric``."""
    rows = []
    for xv, g in df.groupby(x):
        m, lo, hi = mean_ci(g[metric].to_numpy(), n_boot)
        rows.append({x: xv, "mean": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows).sort_values(x)


def errline(ax: plt.Axes, s: pd.DataFrame, x: str, d: str, label: bool = True) -> None:
    ax.plot(s[x], s["mean"], color=COLOUR[d], ls=LINE[d], marker=MARKER[d], label=LABEL[d] if label else None,
            markeredgecolor="white", markeredgewidth=0.6)
    ax.fill_between(s[x], s["lo"], s["hi"], color=COLOUR[d], alpha=0.15, lw=0)


def defence_legend(fig: plt.Figure, ncol: int = 5, y: float = 1.02) -> None:
    handles = [plt.Line2D([], [], color=COLOUR[d], ls=LINE[d], marker=MARKER[d], label=LABEL[d],
                          markeredgecolor="white") for d in DEFENCES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False)


def save(fig: plt.Figure, out: Path, name: str) -> list[Path]:
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p, dpi=DPI["png"] if p.suffix == ".png" else None)
    plt.close(fig)
    return paths


def add_ramp_params(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rc = df["attack"].str.extract(RATE_CAP)
    df["rate"] = pd.to_numeric(rc[0], errors="coerce")
    df["cap"] = pd.to_numeric(rc[1], errors="coerce")
    df["profile"] = np.where(df["attack"].str.contains("backloaded"), "backloaded", "constant")
    df["direction"] = np.where(df["attack"].str.contains("_random_"), "random", "neighbour")
    return df


# --------------------------------------------------------------------------- figures
def fig_pgd_eps(seeds: pd.DataFrame, out: Path, n_boot: int) -> list[Path]:
    main = seeds[seeds["stage"] == "main"]
    clean = main[main["family"] == "none"].assign(eps=0.0)
    pgd = main[(main["family"] == "pgd") & main["attack"].str.contains("_kl_") & (main["targets"] == "all")]
    df = pd.concat([clean, pgd])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, metric, ylab in zip(axes, ("retention", "success"), ("retention (attacked / own clean return)",
                                                                 "success rate"), strict=True):
        for d in DEFENCES:
            errline(ax, series(df[df["defence"] == d], "eps", metric, n_boot), "eps", d)
        ax.axvspan(0, ag.RESEARCH_EPS_MAX, color="#9a9a9a", alpha=0.12, lw=0)
        ax.text(0.01, 0.03, "RESEARCH.md\nbudget (ε ≤ 0.2)", transform=ax.get_xaxis_transform(), fontsize=7,
                color=MUTED, va="bottom")
        ax.set_xlabel("PGD ε (normalised obs units, all drones attacked)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.03, 1.12)
    axes[0].set_title("Return kept under PGD-KL")
    axes[1].set_title("Mission success under PGD-KL")
    defence_legend(fig)
    fig.tight_layout()
    return save(fig, out, "fig1_pgd_eps")


def fig_ramp_rate(seeds: pd.DataFrame, out: Path, n_boot: int) -> list[Path]:
    s = add_ramp_params(seeds)
    ramp = s[(s["family"] == "gps_ramp") & (s["profile"] == "constant") & (s["direction"] == "neighbour")
             & np.isclose(s["cap"], 2.0) & (s["targets"] == "all")]
    panels = [("main", "success", "8 s episodes: success"), ("main", "retention", "8 s episodes: return kept"),
              ("long", "retention", "30 s episodes: return kept")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (stage, metric, title) in zip(axes, panels, strict=True):
        sub = ramp[ramp["stage"] == stage]
        for d in DEFENCES:
            g = sub[sub["defence"] == d]
            if len(g):
                errline(ax, series(g, "rate", metric, n_boot), "rate", d)
        ax.set_xscale("log")
        ticks = sorted(sub["rate"].dropna().unique())
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("ramp rate (m/s, log scale)")
        ax.set_ylabel("success rate" if metric == "success" else "retention")
        ax.set_ylim(-0.03, 1.12)
        ax.set_title(title)
    fig.tight_layout()
    fig.suptitle("Harm-seeking GPS ramp on both drones (cap 2 m, constant profile)", y=1.15, fontsize=10)
    defence_legend(fig, y=1.0)
    paths = save(fig, out, "fig2_ramp_rate")

    heat = s[(s["family"] == "gps_ramp") & (s["stage"] == "main") & (s["profile"] == "constant")
             & (s["direction"] == "neighbour") & (s["targets"] == "all")]
    rates, caps = sorted(heat["rate"].dropna().unique()), sorted(heat["cap"].dropna().unique())
    present = [d for d in DEFENCES if d in set(heat["defence"])]
    fig, axes = plt.subplots(1, len(present), figsize=(2.0 * len(present) + 0.8, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    im = None
    for ax, d in zip(axes, present, strict=True):
        piv = heat[heat["defence"] == d].groupby(["cap", "rate"])["retention"].mean().unstack("rate")
        piv = piv.reindex(index=caps, columns=rates)
        im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
        for (i, j), v in np.ndenumerate(piv.to_numpy()):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(rates)), [f"{r:g}" for r in rates], fontsize=7)
        ax.set_yticks(range(len(caps)), [f"{c:g}" for c in caps])
        ax.set_title(LABEL[d])
        ax.set_xlabel("rate (m/s)")
        ax.grid(False)
    axes[0].set_ylabel("cap (m)")
    fig.colorbar(im, ax=axes, shrink=0.85, label="retention")
    fig.suptitle("Return kept under the GPS ramp, rate × cap (8 s, both drones; success is 0 almost everywhere)",
                 y=1.04, fontsize=9.5)
    return paths + save(fig, out, "fig2b_ramp_heatmap")


def worst_per_seed(seeds: pd.DataFrame, mask: pd.Series, metric: str) -> pd.Series:
    """Per (defence, seed): the minimum over the masked configs of the seed's mean metric."""
    return seeds[mask].groupby(["defence", "model_seed"])[metric].min()


def zero_label(ax: plt.Axes, x: float, m: float) -> None:
    """A zero-height bar is invisible: say 0 instead."""
    if np.isfinite(m) and m < 0.005:
        ax.text(x, 0.01, "0", ha="center", va="bottom", fontsize=6.5, color=MUTED)


def grouped_bars(ax: plt.Axes, groups: dict[str, pd.Series], n_boot: int, ylabel: str) -> None:
    width = 0.8 / len(DEFENCES)
    for gi, (gname, ser) in enumerate(groups.items()):
        for di, d in enumerate(DEFENCES):
            if d not in ser.index.get_level_values(0):
                continue
            m, lo, hi = mean_ci(ser.loc[d].to_numpy(), n_boot)
            x = gi + (di - (len(DEFENCES) - 1) / 2) * width
            ax.bar(x, m, width * 0.9, color=COLOUR[d], label=LABEL[d] if gi == 0 else None)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1, capsize=2)
            zero_label(ax, x, m)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def fig_worst_case(seeds: pd.DataFrame, out: Path, n_boot: int) -> list[Path]:
    main = seeds[seeds["stage"] == "main"]
    masks = {"l_inf\nε ≤ 0.2": main["family"].isin(ag.LINF) & (main["eps"] <= ag.RESEARCH_EPS_MAX + 1e-9),
             "l_inf\nall ε": main["family"].isin(ag.LINF),
             "physical\n(GPS / Byzantine)": main["family"].isin(ag.PHYSICAL)}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    for ax, metric, ylab in zip(axes, ("retention", "success"), ("worst-case retention", "worst-case success"),
                                strict=True):
        grouped_bars(ax, {k: worst_per_seed(main, m, metric) for k, m in masks.items()}, n_boot, ylab)
        ax.set_ylim(0, 1.1)
    axes[0].set_title("Lowest return kept over each attack family")
    axes[1].set_title("Lowest success over each attack family")
    defence_legend(fig)
    fig.tight_layout()
    return save(fig, out, "fig3_worst_case")


ONE_VS_ALL = [("gps_step_mag0.2", "GPS step 0.2 m"), ("gps_ramp_rate0.2_cap2_constant_neighbour", "GPS ramp 0.2 m/s"),
              ("pgd_eps0.5_kl", "PGD ε 0.5"), ("byzantine_mag0.5_step", "Byzantine step 0.5 m")]


def fig_one_vs_all(seeds: pd.DataFrame, out: Path, n_boot: int) -> list[Path]:
    main = seeds[seeds["stage"] == "main"]
    attacks = [(p, t) for p, t in ONE_VS_ALL if (main["attack"] == f"{p}_one").any()]
    fig, axes = plt.subplots(1, len(attacks) + 1, figsize=(2.3 * (len(attacks) + 1), 2.9))
    xs = np.arange(len(DEFENCES))
    for ax, (prefix, title) in zip(axes, attacks, strict=False):
        for k, (tgt, off) in enumerate((("one", -0.2), ("all", 0.2))):
            sub = main[main["attack"] == f"{prefix}_{tgt}"]
            for di, d in enumerate(DEFENCES):
                m, lo, hi = mean_ci(sub.loc[sub["defence"] == d, "success"].to_numpy(), n_boot)
                if not np.isfinite(m):
                    continue
                ax.bar(xs[di] + off, m, 0.38, color=COLOUR[d], alpha=1.0 if k else 0.45,
                       hatch=None if k else "////", edgecolor="white", lw=0)
                ax.errorbar(xs[di] + off, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.9, capsize=1.5)
                zero_label(ax, xs[di] + off, m)
        ax.set_xticks(xs, [LABEL[d] for d in DEFENCES], rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("success rate")
    h2 = ag.h2_spillover(seeds, n_boot).set_index("defence").reindex(DEFENCES)
    ax = axes[-1]
    for di, d in enumerate(DEFENCES):
        if not np.isfinite(h2.loc[d, "others_err_ratio_geomean"]):
            continue
        m, (lo, hi) = h2.loc[d, "others_err_ratio_geomean"], h2.loc[d, "ratio_ci"]
        ax.bar(xs[di], m, 0.7, color=COLOUR[d])
        ax.errorbar(xs[di], m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.9, capsize=2)
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(xs, [LABEL[d] for d in DEFENCES], rotation=45, ha="right", fontsize=7)
    ax.set_title("H2: healthy drone's error\n÷ its clean error (1-of-N)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc="#8a8a8a", alpha=0.45, hatch="////", ec="white", lw=0,
                             label="1 of N drones attacked"),
               plt.Rectangle((0, 0), 1, 1, fc="#8a8a8a", label="all N drones attacked")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    return save(fig, out, "fig4_one_vs_all")


def fig_detectability(seeds: pd.DataFrame, out: Path) -> list[Path]:
    df = seeds[seeds["family"] != "none"].groupby(["stage", "defence", "attack", "family"], as_index=False)[
        ["detected", "damage_frac"]].mean()
    stages = [s for s in ("main", "long") if (df["stage"] == s).any()]
    fig, axes = plt.subplots(1, len(stages), figsize=(4.2 * len(stages), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, stage in zip(axes, stages, strict=True):
        sub = df[df["stage"] == stage]
        for d in DEFENCES:
            for fam, mk in FAMILY_MARKER.items():
                g = sub[(sub["defence"] == d) & (sub["family"] == fam)]
                if len(g):
                    filled = mk not in ("x", "+", ".")
                    ax.scatter(g["detected"], g["damage_frac"], marker=mk, s=22 if filled else 30,
                               facecolor=COLOUR[d], edgecolor="white" if filled else None,
                               linewidths=0.4 if filled else 1.0, alpha=0.85)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvspan(-0.02, 0.2, color="#9a9a9a", alpha=0.12, lw=0)
        ax.text(0.0, 0.98, "stealthy\n(≤ 20% detected)", transform=ax.get_xaxis_transform(), fontsize=7,
                color=MUTED, va="top")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("detection rate (chi-square innovation test, 1% false alarms)")
        ax.set_title("8 s episodes, all configs" if stage == "main" else "30 s episodes, slow ramps")
    axes[0].set_ylabel("damage (fraction of clean return lost)")
    fam_handles = [plt.Line2D([], [], ls="", marker=mk, color=MUTED, label=f.replace("_", " "))
                   for f, mk in FAMILY_MARKER.items() if f in set(df["family"])]
    defence_legend(fig, y=1.08)
    fig.legend(handles=fam_handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(fam_handles),
               frameon=False, fontsize=7.5)
    fig.tight_layout()
    return save(fig, out, "fig5_detectability")


TRAIN_RUN = re.compile(r"^(?:baseline|defences)_pybullet_n2_(none|noise|pgd_at|sa_reg|ramp_aug)_s(\d+)$")


def load_training(root: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(root.glob("*/progress.csv")):
        m = TRAIN_RUN.match(p.parent.name)
        if m:
            df = pd.read_csv(p, usecols=["global_step", "episode/return", "episode/success"])
            frames.append(df.assign(defence=m.group(1), seed=int(m.group(2))))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_training(train: pd.DataFrame, out: Path, n_boot: int, points: int = 150) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, col, ylab in zip(axes, ("episode/return", "episode/success"), ("episode return", "success rate"),
                             strict=True):
        for d in DEFENCES:
            g = train[train["defence"] == d]
            if g.empty:
                continue
            grid = np.linspace(g["global_step"].min(), g.groupby("seed")["global_step"].max().min(), points)
            ys = []
            for _, r in g.groupby("seed"):
                r = r.dropna(subset=[col]).sort_values("global_step")
                sm = r[col].rolling(max(1, len(r) // 50), min_periods=1).mean()
                ys.append(np.interp(grid, r["global_step"], sm))
            y = np.stack(ys)
            idx = np.random.default_rng(0).integers(0, len(y), (n_boot, len(y)))
            lo, hi = np.quantile(y[idx].mean(axis=1), [0.025, 0.975], axis=0)
            ax.plot(grid / 1e6, y.mean(0), color=COLOUR[d], ls=LINE[d], lw=1.6)
            ax.fill_between(grid / 1e6, lo, hi, color=COLOUR[d], alpha=0.15, lw=0)
        ax.set_xlabel("environment steps (millions)")
        ax.set_ylabel(ylab)
    axes[0].set_title("Training return (under each defence's own perturbation)")
    axes[1].set_title("Training success")
    defence_legend(fig)
    fig.tight_layout()
    return save(fig, out, "fig6_training")


# --------------------------------------------------------------------------- smoke data
def synthetic_training(root: Path, seeds: int = 2, rows: int = 60) -> None:
    rng = np.random.default_rng(0)
    for d in DEFENCES:
        for s in range(seeds):
            steps = np.arange(1, rows + 1) * 2048
            ret = 300 * (1 - np.exp(-steps / 4e4)) + rng.normal(0, 5, rows)
            run = root / f"{'baseline' if d == 'none' else 'defences'}_pybullet_n2_{d}_s{s}"
            run.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"global_step": steps, "episode/return": ret,
                          "episode/success": np.clip(ret / 320, 0, 1)}).to_csv(run / "progress.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    c = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    set_style()
    tmp = None
    if c.smoke:
        import aggregate as agg_script  # scripts/ is on sys.path when run as a script

        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        agg_script.synthetic_runs(root / "eval", seeds=3, episodes=2)
        seeds = ag.per_seed(ag.load_episodes(root / "eval"))
        synthetic_training(root / "train")
        c.runs_root, c.out_dir, c.n_boot = str(root / "train"), "results/smoke_figures", 200
        DPI["png"] = 60
    else:
        seeds = pd.read_parquet(c.seeds_file)
    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [*fig_pgd_eps(seeds, out, c.n_boot), *fig_ramp_rate(seeds, out, c.n_boot),
             *fig_worst_case(seeds, out, c.n_boot), *fig_one_vs_all(seeds, out, c.n_boot),
             *fig_detectability(seeds, out)]
    train = load_training(Path(c.runs_root))
    if train.empty:
        print(f"no training progress.csv under {c.runs_root}; skipping fig6")
    else:
        paths += fig_training(train, out, c.n_boot)
    print("\n".join(f"wrote {p}" for p in paths))
    if tmp is not None:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
