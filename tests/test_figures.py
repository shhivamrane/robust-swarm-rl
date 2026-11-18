"""M7: figure and GIF scripts run end to end on --smoke data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_figures as mf
import make_gifs as mg


def test_mean_ci_brackets_mean() -> None:
    m, lo, hi = mf.mean_ci(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), n_boot=500)
    assert lo < m < hi and m == 3.0
    assert mf.mean_ci(np.array([np.nan, 2.0]), 100) == (2.0, 2.0, 2.0)


def test_ramp_params_parsed() -> None:
    import pandas as pd

    df = mf.add_ramp_params(pd.DataFrame({"attack": ["gps_ramp_rate0.05_cap0.67_backloaded_neighbour_all",
                                                     "gps_ramp_rate0.2_cap2_constant_random_one"]}))
    assert df["rate"].tolist() == [0.05, 0.2] and df["cap"].tolist() == [0.67, 2.0]
    assert df["profile"].tolist() == ["backloaded", "constant"]
    assert df["direction"].tolist() == ["neighbour", "random"]


def test_figures_smoke() -> None:
    assert mf.main(["--smoke"]) == 0
    out = Path("results/smoke_figures")
    for stem in ("fig1_pgd_eps", "fig2_ramp_rate", "fig2b_ramp_heatmap", "fig3_worst_case", "fig4_one_vs_all",
                 "fig5_detectability", "fig6_training"):
        assert (out / f"{stem}.pdf").stat().st_size > 0 and (out / f"{stem}.png").stat().st_size > 0


def test_gif_compose_holds_shorter_panel() -> None:
    a = [Image.new("RGB", (40, 30), (255, 0, 0))] * 3
    b = [Image.new("RGB", (40, 30), (0, 0, 255))] * 5
    frames = mg.compose((a, ["s"] * 3, "L"), (b, ["s CRASHED"] * 5, "R"), "title", hold=2)
    assert len(frames) == 7 and frames[0].size == (84, 70)


def test_gifs_smoke() -> None:
    assert mg.main(["--smoke"]) == 0
    gif = Image.open("results/smoke_gifs/smoke_ramp.gif")
    assert gif.n_frames > 2
