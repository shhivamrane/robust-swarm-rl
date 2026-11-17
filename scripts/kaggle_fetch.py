"""Download finished Kaggle runs into results/runs/<run_name>/.

Examples:
    python scripts/kaggle_fetch.py                        # every finished run in the manifest
    python scripts/kaggle_fetch.py --sweep baseline
    python scripts/kaggle_fetch.py --only baseline_pybullet_n2_none_s0 --wandb-sync
    python scripts/kaggle_fetch.py --smoke                # show what would be fetched

Raw kernel output goes to results/kaggle/output/<run>/ (re-downloaded each time). The run
directory inside it is merged into results/runs/<run>/, and kernel_info.json, benchmark.json
and the kernel log are copied to results/runs/<run>/kaggle/. ``--wandb-sync`` uploads offline
W&B runs (kernels without the WANDB_API_KEY secret log offline).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from swarm_robust.utils import kaggle_tools as kt

FINISHED = {"complete", "error"}


@dataclass
class FetchConfig:
    sweep: str | None = None
    only: list[str] | None = None
    all: bool = False  # fetch whatever exists, even for runs not marked finished
    wandb_sync: bool = False
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> FetchConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", help="only runs of this sweep")
    p.add_argument("--only", nargs="+", help="only these run names")
    p.add_argument("--all", action="store_true", help="don't require last_status complete/error")
    p.add_argument("--wandb-sync", action="store_true", help="run `wandb sync` on offline W&B runs")
    p.add_argument("--smoke", action="store_true", help="list what would be fetched, download nothing")
    return FetchConfig(**vars(p.parse_args(argv)))


def merge_output(name: str, raw: Path, dest: Path) -> list[str]:
    """Copy a kernel's raw output into results/runs/<name>/; returns the files found."""
    src_run = raw / "runs" / name
    if src_run.exists():
        shutil.copytree(src_run, dest, dirs_exist_ok=True)
    meta = dest / "kaggle"
    meta.mkdir(parents=True, exist_ok=True)
    for p in raw.iterdir():
        if p.is_file():  # kernel_info.json, benchmark.json, <slug>.log
            shutil.copy2(p, meta / p.name)
    return sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file() and "wandb" not in p.parts)


def summarise(dest: Path) -> str:
    parts = []
    for fname in ("status.json", "eval.json"):
        f = dest / fname
        if f.exists():
            d = json.loads(f.read_text())
            if fname == "status.json" and d.get("kind") == "eval":
                st = ", ".join(f"{k} rc {v['returncode']} {v['t_s'] / 3600:.2f} h" for k, v in d["stages"].items())
                parts.append(f"complete={d['complete']} eval of {d['model']}: {st or 'no stage finished'}")
            elif fname == "status.json":
                parts.append(f"complete={d['complete']} steps={d['global_step']:,}/{d['total_steps']:,}")
            else:
                m = d["mean"]
                parts.append(f"eval return {m['return']:.1f} pos_err {m['pos_error']:.3f} crash {m['crashed']:.2f}")
    info = dest / "kaggle" / "kernel_info.json"
    if info.exists():
        d = json.loads(info.read_text())
        parts.append(f"python {d.get('install', {}).get('venv_python')} setup {d.get('t_setup_s')} s "
                     f"train {d.get('t_train_s')} s rc {d.get('train_returncode')}")
    return "; ".join(parts) if parts else "no status.json/eval.json (did the run start? see kaggle/*.log)"


def wandb_sync(dest: Path) -> None:
    offline = sorted((dest / "wandb").glob("offline-run-*"))
    if offline:
        subprocess.run([sys.executable, "-m", "wandb", "sync", *map(str, offline)], check=False)


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    manifest = kt.load_manifest()
    n = 0
    for name, e in sorted(manifest["runs"].items()):
        if (cfg.sweep and e["sweep"] != cfg.sweep) or (cfg.only and name not in cfg.only):
            continue
        if not cfg.all and e.get("last_status") not in FINISHED:
            print(f"[wait] {name}: last status {e.get('last_status')!r} (run kaggle_status.py, or --all)")
            continue
        if cfg.smoke:
            print(f"[would fetch] {name} <- {e['kernel_id']}")
            continue
        raw = kt.KAGGLE_STATE / "output" / name
        if raw.exists():
            shutil.rmtree(raw)
        raw.mkdir(parents=True)
        try:
            kt.run_kaggle(["kernels", "output", e["kernel_id"], "-p", str(raw), "-o", "-q"])
        except RuntimeError as err:
            print(f"[fail] {name}: {err}")
            continue
        dest = kt.RUNS_DIR / name
        files = merge_output(name, raw, dest)
        e["fetched_at"] = kt.now()
        kt.save_manifest(manifest)
        n += 1
        print(f"[fetched] {name} -> {dest} ({len(files)} files)\n    {summarise(dest)}")
        if cfg.wandb_sync:
            wandb_sync(dest)
    if not cfg.smoke:
        print(f"fetched {n} run(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
