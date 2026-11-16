"""Push one private Kaggle CPU kernel per (run, seed) in a sweep YAML.

Examples:
    python scripts/kaggle_launch.py --build-wheel --username <you>   # once: PyBullet wheels
    python scripts/kaggle_launch.py configs/smoke.yaml               # 2-min pipeline check
    python scripts/kaggle_launch.py configs/baseline.yaml            # 5 seeds x vanilla PPO
    python scripts/kaggle_launch.py configs/baseline.yaml --seeds 3 --resume   # continue one run
    python scripts/kaggle_launch.py configs/baseline.yaml --dry-run  # build kernel folders only
    python scripts/kaggle_launch.py --smoke                          # = configs/smoke.yaml --dry-run

Each run is named ``<sweep>_<run>_s<seed>`` (kernel ``sr-<sweep>-<run>-s<seed>``) and embeds the current repo code (see
``swarm_robust.utils.kaggle_tools``). Re-pushing the same run creates a new kernel version.
``--resume`` embeds the run directory previously downloaded by ``kaggle_fetch.py`` so training
continues from ``checkpoints/latest.pt``. Launches are recorded in results/kaggle/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from swarm_robust.utils import kaggle_tools as kt


@dataclass
class LaunchConfig:
    sweep: str | None = None  # path to a sweep YAML
    username: str | None = None
    seeds: list[int] | None = None  # subset of the sweep's seeds
    only: list[str] | None = None  # subset of run names
    resume: bool = False
    force: bool = False  # resume/relaunch even if the run is already complete
    build_wheel: bool = False
    wheel_kernel: bool = True  # attach <user>/sr-build-wheel output as an input
    wheel_dataset: str | None = None  # alternatively, a Dataset with the wheels (<user>/<slug>)
    dry_run: bool = False
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> LaunchConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", nargs="?", help="sweep YAML, e.g. configs/smoke.yaml")
    p.add_argument("--username", help="Kaggle username (remembered in the manifest after first use)")
    p.add_argument("--seeds", type=int, nargs="+", help="only these seeds")
    p.add_argument("--only", nargs="+", help="only these run names (as in the YAML)")
    p.add_argument("--resume", action="store_true", help="continue from fetched results/runs/<run>/")
    p.add_argument("--force", action="store_true", help="relaunch even if the fetched run is complete")
    p.add_argument("--build-wheel", action="store_true", help="push the PyBullet wheel-build kernel")
    p.add_argument("--no-wheel-kernel", dest="wheel_kernel", action="store_false",
                   help="don't attach the sr-build-wheel kernel output")
    p.add_argument("--wheel-dataset", help="attach this Dataset (owner/slug) holding the wheels")
    p.add_argument("--dry-run", action="store_true", help="write kernel folders, don't push")
    p.add_argument("--smoke", action="store_true", help="dry run of configs/smoke.yaml")
    ns = p.parse_args(argv)
    cfg = LaunchConfig(**vars(ns))
    if cfg.smoke:
        cfg.sweep = cfg.sweep or str(kt.REPO_ROOT / "configs" / "smoke.yaml")
        cfg.dry_run = True
    if not cfg.sweep and not cfg.build_wheel:
        p.error("give a sweep YAML or --build-wheel")
    return cfg


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=kt.REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                               cwd=kt.REPO_ROOT, capture_output=True, text=True, check=False).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def push(folder: Path, dry_run: bool) -> str:
    if dry_run:
        return f"dry run: kernel folder written to {folder}"
    out = kt.run_kaggle(["kernels", "push", "-p", str(folder)])
    return (out.stdout + out.stderr).strip()


def launch_build_wheel(cfg: LaunchConfig, user: str) -> None:
    kid = f"{user}/{kt.WHEEL_KERNEL_SLUG}"
    src = (kt.REPO_ROOT / "kaggle" / "build_wheel" / "build_wheel.py").read_text()
    folder = kt.write_kernel_dir(kt.KAGGLE_STATE / "kernels" / kt.WHEEL_KERNEL_SLUG,
                                 kt.kernel_metadata(kid, "build_wheel.py", [], []), src)
    print(push(folder, cfg.dry_run))


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    user = kt.resolve_username(cfg.username) if not cfg.dry_run else (cfg.username or "USERNAME")
    manifest = kt.load_manifest()
    if not cfg.dry_run:
        manifest["username"] = user
        kt.save_manifest(manifest)
    if cfg.build_wheel:
        launch_build_wheel(cfg, user)
        if not cfg.sweep:
            return 0

    sweep = kt.load_sweep(cfg.sweep)
    kernel_sources = [f"{user}/{kt.WHEEL_KERNEL_SLUG}"] if cfg.wheel_kernel else []
    dataset_sources = [cfg.wheel_dataset] if cfg.wheel_dataset else []
    commit = git_commit()
    if commit.endswith("-dirty") and not cfg.dry_run:
        print(f"note: uncommitted changes in src/scripts/configs are included in the kernels ({commit})")
    failures = 0
    for run in sweep.runs:
        if cfg.only and run.name not in cfg.only:
            continue
        for seed in run.seeds:
            if cfg.seeds is not None and seed not in cfg.seeds:
                continue
            name = kt.run_name(sweep.sweep, run.name, seed)
            kid = f"{user}/{kt.kernel_slug(name)}"
            resume_dir = None
            local = kt.RUNS_DIR / name
            if cfg.resume:
                if not (local / "checkpoints" / "latest.pt").exists():
                    print(f"[skip] {name}: no fetched checkpoint at {local}; run kaggle_fetch.py first")
                    failures += 1
                    continue
                status = json.loads((local / "status.json").read_text()) if (local / "status.json").exists() else {}
                if status.get("complete") and not cfg.force:
                    print(f"[skip] {name}: already complete (use --force to relaunch)")
                    continue
                resume_dir = local
            spec = {"run_name": name, "seed": seed, "sweep": sweep.sweep, "git_commit": commit,
                    "train_args": kt.args_to_cli(run.args), "launched_at": kt.now(),
                    "benchmark_args": sweep.kernel.get("benchmark_args")}
            code = kt.render_entry(spec, kt.build_payload(resume_dir, name))
            folder = kt.write_kernel_dir(kt.KAGGLE_STATE / "kernels" / name,
                                         kt.kernel_metadata(kid, "entry.py", kernel_sources, dataset_sources), code)
            try:
                msg = push(folder, cfg.dry_run)
            except RuntimeError as e:
                print(f"[fail] {name}: {e}")
                failures += 1
                continue
            print(f"[{'dry' if cfg.dry_run else 'pushed'}] {name} -> {kid} ({len(code) / 1024:.0f} KiB)\n    {msg}")
            if not cfg.dry_run:
                entry = manifest["runs"].setdefault(name, {"kernel_id": kid, "sweep": sweep.sweep, "seed": seed,
                                                           "pushes": []})
                entry.update(kernel_id=kid, args=run.args, last_status="queued")
                entry["pushes"].append({"at": spec["launched_at"], "resume": resume_dir is not None,
                                        "commit": commit})
                kt.save_manifest(manifest)
    if not cfg.dry_run:
        print("poll with: python scripts/kaggle_status.py   |   download with: python scripts/kaggle_fetch.py")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
