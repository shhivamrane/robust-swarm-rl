"""Kaggle pipeline tests that run offline: sweep parsing, payloads, kernel folders, and the
entry script end to end in local mode (SR_KAGGLE_LOCAL), using MPE for speed."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from swarm_robust.utils import kaggle_tools as kt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
needs_mpe = pytest.mark.skipif(importlib.util.find_spec("mpe2") is None, reason="mpe2 not installed")


def test_args_to_cli() -> None:
    cli = kt.args_to_cli({"n_drones": 2, "smoke": True, "anneal_lr": False, "defence": "none",
                          "env_kwargs": {"reward_type": "exp"}, "num_envs": [1, 4], "skip": None})
    assert cli == ["--n-drones", "2", "--smoke", "--no-anneal-lr", "--defence", "none",
                   "--env-kwargs", '{"reward_type": "exp"}', "--num-envs", "1", "4"]


def test_cli_args_are_accepted_by_train() -> None:
    import train as train_script

    for yml in ("smoke.yaml", "baseline.yaml", "defences.yaml"):
        for run in kt.load_sweep(ROOT / "configs" / yml).runs:
            tc, _pc, _dc = train_script.parse_args(kt.args_to_cli(run.args))
            assert tc.env == "pybullet" and tc.n_drones == 2


def test_sweeps_and_slugs() -> None:
    base = kt.load_sweep(ROOT / "configs" / "baseline.yaml")
    assert base.runs[0].seeds == [0, 1, 2, 3, 4]
    assert base.runs[0].args["total_steps"] == 3_000_000 and base.runs[0].args["defence"] == "none"
    name = kt.run_name("baseline", "pybullet_n2_none", 0)
    assert name == "baseline_pybullet_n2_none_s0" and kt.kernel_slug(name) == "sr-baseline-pybullet-n2-none-s0"
    with pytest.raises(ValueError):
        kt.slugify("x" * 60)


def test_parse_status() -> None:
    assert kt.parse_status('u/k has status "KernelWorkerStatus.COMPLETE"') == "complete"
    assert kt.parse_status('u/k has status "running"') == "running"
    assert kt.parse_status("404 not found") == "unknown"


def test_payload_roundtrip_with_resume_dir(tmp_path) -> None:
    run = tmp_path / "myrun"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "latest.pt").write_bytes(b"ck")
    (run / "checkpoints" / "update_10.pt").write_bytes(b"old")
    (run / "wandb").mkdir()
    (run / "wandb" / "big.bin").write_bytes(b"x")
    (run / "progress.csv").write_text("a\n1\n")
    kt.extract_payload(kt.build_payload(run), tmp_path / "out")
    out = tmp_path / "out"
    assert (out / "code" / "src" / "swarm_robust" / "algos" / "ppo.py").exists()
    assert (out / "code" / "scripts" / "train.py").exists() and (out / "code" / "pyproject.toml").exists()
    assert not list((out / "code").rglob("__pycache__"))
    assert (out / "run" / "checkpoints" / "latest.pt").read_bytes() == b"ck"
    assert not (out / "run" / "checkpoints" / "update_10.pt").exists() and not (out / "run" / "wandb").exists()
    assert (out / "run" / "progress.csv").exists()


def test_launch_dry_run_writes_kernel_folders(tmp_path, monkeypatch) -> None:
    import kaggle_launch

    monkeypatch.setattr(kt, "KAGGLE_STATE", tmp_path)
    assert kaggle_launch.main([str(ROOT / "configs" / "baseline.yaml"), "--dry-run", "--username", "me"]) == 0
    folders = sorted(p.name for p in (tmp_path / "kernels").iterdir())
    assert folders == [f"baseline_pybullet_n2_none_s{s}" for s in range(5)]
    meta = json.loads((tmp_path / "kernels" / "baseline_pybullet_n2_none_s3" / "kernel-metadata.json").read_text())
    assert meta["id"] == "me/sr-baseline-pybullet-n2-none-s3" and meta["title"] == "sr-baseline-pybullet-n2-none-s3"
    assert meta["kernel_type"] == "script" and meta["is_private"] and not meta["enable_gpu"]
    assert meta["enable_internet"] and meta["kernel_sources"] == ["me/sr-build-wheel"]
    code = (tmp_path / "kernels" / "baseline_pybullet_n2_none_s3" / "entry.py").read_text()
    compile(code, "entry.py", "exec")
    assert "__PAYLOAD__" not in code and '"seed": 3' in code
    assert not (tmp_path / "manifest.json").exists()  # dry runs leave no manifest entry


def _run_entry(tmp_path: Path, spec: dict, resume_dir: Path | None = None,
               models: dict[str, Path] | None = None) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    entry = tmp_path / "entry.py"
    entry.write_text(kt.render_entry(spec, kt.build_payload(resume_dir, models=models)), encoding="utf-8")
    env = {**os.environ, "SR_KAGGLE_LOCAL": str(tmp_path / "kaggle")}
    proc = subprocess.run([sys.executable, str(entry)], env=env, capture_output=True, text=True,
                          timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads((tmp_path / "kaggle" / "working" / "kernel_info.json").read_text())


@needs_mpe
def test_entry_script_local_mode_and_resume(tmp_path) -> None:
    args = ["--env", "mpe", "--smoke", "--num-envs", "1", "--total-steps", "256", "--wandb", "disabled"]
    spec = {"run_name": "mpe_smoke_s0", "seed": 0, "train_args": args, "benchmark_args": None}
    info = _run_entry(tmp_path, spec)
    run = tmp_path / "kaggle" / "working" / "runs" / "mpe_smoke_s0"
    assert info["train_returncode"] == 0 and info["install"]["local_test"]
    for f in ("checkpoints/latest.pt", "checkpoints/final.pt", "progress.csv", "eval.json", "status.json"):
        assert (run / f).exists(), f
    status = json.loads((run / "status.json").read_text())
    assert status["complete"] and status["global_step"] == 256 and not status["resumed"]

    # Resume: embed the finished run dir with a larger budget; training continues past 256 steps.
    spec2 = {**spec, "train_args": [a if a != "256" else "512" for a in args]}
    _run_entry(tmp_path / "second", spec2, resume_dir=run)
    status2 = json.loads((tmp_path / "second" / "kaggle" / "working" / "runs" / "mpe_smoke_s0" /
                          "status.json").read_text())
    assert status2["resumed"] and status2["global_step"] == 512

    # Eval mode (M6): embed the trained run and run two attack_eval stages on it.
    stage_args = ["--attacks", "configs/attacks_smoke.yaml", "--episodes", "1", "--calib-episodes", "2",
                  "--calib-draws", "3", "--workers", "1"]
    spec3 = {"run_name": "eval_x_s0", "seed": 0, "train_args": [], "benchmark_args": None, "mode": "eval",
             "model": "mpe_smoke_s0", "stages": [{"name": "main", "args": stage_args},
                                                 {"name": "b", "args": stage_args + ["--only", "none"]}]}
    info3 = _run_entry(tmp_path / "third", spec3, models={"mpe_smoke_s0": run})
    out = tmp_path / "third" / "kaggle" / "working" / "runs" / "eval_x_s0"
    st = json.loads((out / "status.json").read_text())
    assert info3["train_returncode"] == 0 and st["complete"] and set(st["stages"]) == {"main", "b"}
    for stage in ("main", "b"):
        assert (out / stage / "episodes.csv").exists() and (out / stage / "calibration.json").exists()
    assert len((out / "b" / "summary.csv").read_text().splitlines()) == 2  # header + the `none` row


def test_eval_sweep_parses_and_stage_args_are_accepted(tmp_path, monkeypatch) -> None:
    import attack_eval
    import kaggle_launch

    sw = kt.load_sweep(ROOT / "configs" / "eval_sweep.yaml")
    assert sw.kind == "eval" and [r.name for r in sw.runs] == ["none", "noise", "pgd_at", "sa_reg", "ramp_aug"]
    assert all(r.seeds == [0, 1, 2, 3, 4] for r in sw.runs)
    for st in sw.stages:
        c = attack_eval.parse_args(["--runs", "x", *kt.args_to_cli(st["args"])])
        assert (ROOT / c.attacks).exists() and c.episodes in (20, 50)
    long_cfg = attack_eval.parse_args(["--runs", "x", *kt.args_to_cli(sw.stages[1]["args"])])
    assert json.loads(long_cfg.env_kwargs) == {"episode_len_sec": 30.0}

    # Dry-run launch embeds each model; a missing model is skipped and reported.
    runs = tmp_path / "runs"
    for r in sw.runs:
        (runs / f"{r.model}_s0" / "checkpoints").mkdir(parents=True)
        (runs / f"{r.model}_s0" / "checkpoints" / "final.pt").write_bytes(b"ck")
    monkeypatch.setattr(kt, "KAGGLE_STATE", tmp_path / "state")
    monkeypatch.setattr(kt, "RUNS_DIR", runs)
    rc = kaggle_launch.main([str(ROOT / "configs" / "eval_sweep.yaml"), "--dry-run", "--username", "me", "--seeds", "0", "1"])
    assert rc == 1  # seed 1 models are missing
    folders = sorted(p.name for p in (tmp_path / "state" / "kernels").iterdir())
    assert folders == sorted(f"eval_{r.name}_s0" for r in sw.runs)
    code = (tmp_path / "state" / "kernels" / "eval_pgd_at_s0" / "entry.py").read_text()
    assert '"mode": "eval"' in code and "defences_pybullet_n2_pgd_at_s0" in code


def test_push_raises_on_refused_push(monkeypatch, tmp_path) -> None:
    import subprocess

    import kaggle_launch

    refused = subprocess.CompletedProcess([], 0, "Kernel push error: Maximum batch CPU session count of 5 reached.", "")
    monkeypatch.setattr(kt, "run_kaggle", lambda args, check=True: refused)
    with pytest.raises(RuntimeError, match="Maximum batch"):
        kaggle_launch.push(tmp_path, dry_run=False)
    ok = subprocess.CompletedProcess([], 0, "Kernel version 1 successfully pushed.", "")
    monkeypatch.setattr(kt, "run_kaggle", lambda args, check=True: ok)
    assert "successfully" in kaggle_launch.push(tmp_path, dry_run=False)
