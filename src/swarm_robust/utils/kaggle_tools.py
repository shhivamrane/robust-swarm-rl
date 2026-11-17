"""Helpers shared by ``scripts/kaggle_launch.py``, ``kaggle_status.py`` and ``kaggle_fetch.py``.

How code reaches Kaggle: the launcher packs ``src/``, ``scripts/``, ``configs/`` and
``pyproject.toml`` into a base64 tar.gz and pastes it into a copy of
``kaggle/run_template/entry.py``, which becomes the kernel's single script file. Each kernel
therefore runs exactly the local code it was launched from, with no GitHub clone or
code-Dataset to keep in sync. For ``--resume`` the fetched run directory (checkpoint,
progress.csv) is packed in as well.

Local state lives in ``results/kaggle/``: ``manifest.json`` (one entry per launched run),
``kernels/<run>/`` (generated kernel folders) and ``output/<run>/`` (raw downloads).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
KAGGLE_STATE = REPO_ROOT / "results" / "kaggle"
MANIFEST = KAGGLE_STATE / "manifest.json"
RUNS_DIR = REPO_ROOT / "results" / "runs"
ENTRY_TEMPLATE = REPO_ROOT / "kaggle" / "run_template" / "entry.py"
WHEEL_KERNEL_SLUG = "sr-build-wheel"
CODE_PATHS = ("src", "scripts", "configs", "pyproject.toml", "README.md")
MAX_SLUG = 50  # Kaggle kernel slugs are short; keep well inside the limit


# --------------------------------------------------------------------------- sweep files
@dataclass
class RunSpec:
    name: str  # base name; the run name is f"{sweep}_{name}_s{seed}"
    args: dict[str, Any]
    seeds: list[int]
    model: str | None = None  # eval sweeps: base name of the trained run, evaluated at results/runs/<model>_s<seed>


@dataclass
class Sweep:
    sweep: str
    runs: list[RunSpec]
    kernel: dict[str, Any] = field(default_factory=dict)  # options for entry.py (e.g. benchmark)
    kind: str = "train"  # "train" (scripts/train.py) or "eval" (scripts/attack_eval.py stages)
    stages: list[dict[str, Any]] = field(default_factory=list)  # eval: [{name, args}] run in order


def load_sweep(path: str | Path) -> Sweep:
    """Parse a sweep YAML (``configs/smoke.yaml``: training; ``configs/eval_sweep.yaml``: evaluation)."""
    d = yaml.safe_load(Path(path).read_text())
    defaults = d.get("defaults", {}) or {}
    seeds = d.get("seeds", [0])
    runs = []
    for r in d["runs"]:
        runs.append(RunSpec(r["name"], {**defaults, **(r.get("args") or {})}, r.get("seeds", seeds), r.get("model")))
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate run names in {path}: {names}")
    kind = d.get("kind", "train")
    if kind not in ("train", "eval"):
        raise ValueError(f"{path}: kind must be train or eval, not {kind!r}")
    stages = d.get("stages", []) or []
    if kind == "eval" and (not stages or any(r.model is None for r in runs)):
        raise ValueError(f"{path}: an eval sweep needs `stages` and a `model` for every run")
    return Sweep(d["sweep"], runs, d.get("kernel", {}) or {}, kind, stages)


def args_to_cli(args: dict[str, Any]) -> list[str]:
    """``{"n_drones": 2, "smoke": True, "env_kwargs": {...}}`` -> ``["--n-drones", "2", "--smoke", ...]``."""
    out: list[str] = []
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out.append(flag if v else "--no-" + k.replace("_", "-"))
        elif isinstance(v, (list, tuple)):
            out += [flag, *map(str, v)]
        elif isinstance(v, dict):
            out += [flag, json.dumps(v)]
        elif v is not None:
            out += [flag, str(v)]
    return out


def slugify(text: str) -> str:
    """Lowercase, alphanumerics and single hyphens, the form Kaggle derives from a title."""
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(s) > MAX_SLUG:
        raise ValueError(f"slug too long ({len(s)} > {MAX_SLUG}): {s}; shorten the sweep or run name")
    return s


def run_name(sweep: str, base: str, seed: int) -> str:
    """Unique across sweeps, so smoke and baseline results never share a directory."""
    return f"{sweep}_{base}_s{seed}"


def kernel_slug(name: str) -> str:
    """``baseline_pybullet_n2_none_s0`` -> ``sr-baseline-pybullet-n2-none-s0``."""
    return slugify(f"sr-{name}")


# --------------------------------------------------------------------------- payload
def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(ti.name).parts
    if any(p in ("__pycache__", ".pytest_cache", ".ruff_cache", "wandb") or p.endswith(".egg-info")
           for p in parts):
        return None
    return ti


MODEL_FILES = ("config.json", "status.json", "eval.json", "checkpoints/final.pt")


def build_payload(resume_dir: Path | None = None, run_name: str | None = None,
                  models: dict[str, Path] | None = None) -> str:
    """Base64 tar.gz of the repo code (under ``code/``) and optionally a run dir (under ``run/``).

    For a resume only ``checkpoints/latest.pt`` is kept from the checkpoints folder, and W&B
    files are dropped; the kernel continues from there. ``models`` (eval sweeps) adds trained
    runs under ``models/<name>/`` with just the files needed to load the final policy.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in CODE_PATHS:
            p = REPO_ROOT / rel
            if p.exists():
                tar.add(p, arcname=f"code/{rel}", filter=_tar_filter)
        if resume_dir is not None:
            for p in sorted(resume_dir.rglob("*")):
                rel = p.relative_to(resume_dir)
                if p.is_dir() or "wandb" in rel.parts:
                    continue
                if rel.parts[0] == "checkpoints" and rel.name != "latest.pt":
                    continue
                tar.add(p, arcname=f"run/{rel.as_posix()}")
        for mname, mdir in (models or {}).items():
            if not (mdir / "checkpoints" / "final.pt").exists():
                raise FileNotFoundError(f"{mdir}/checkpoints/final.pt missing; fetch the trained run first")
            for rel in MODEL_FILES:
                if (mdir / rel).exists():
                    tar.add(mdir / rel, arcname=f"models/{mname}/{rel}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_payload(payload: str, dest: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")


def render_entry(run_spec: dict[str, Any], payload: str) -> str:
    """Fill the two placeholders of the entry template."""
    src = ENTRY_TEMPLATE.read_text()
    assert src.count('"__RUN_SPEC__"') == 1 and src.count('"__PAYLOAD__"') == 1, "template placeholders"
    src = src.replace('"__RUN_SPEC__"', repr(json.dumps(run_spec)))
    return src.replace('"__PAYLOAD__"', repr(payload))


def kernel_metadata(kernel_id: str, code_file: str, kernel_sources: list[str],
                    dataset_sources: list[str]) -> dict[str, Any]:
    return {
        "id": kernel_id, "title": kernel_id.split("/", 1)[1], "code_file": code_file,
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": dataset_sources, "competition_sources": [],
        "kernel_sources": kernel_sources, "model_sources": [],
    }


def write_kernel_dir(folder: Path, meta: dict[str, Any], code: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / meta["code_file"]).write_text(code, encoding="utf-8", newline="\n")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


# --------------------------------------------------------------------------- manifest
def load_manifest() -> dict[str, Any]:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"username": None, "runs": {}}


def save_manifest(m: dict[str, Any]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2))
    os.replace(tmp, MANIFEST)


def resolve_username(cli_value: str | None) -> str:
    """--username > $KAGGLE_USERNAME > legacy ~/.kaggle/kaggle.json > the last one used."""
    if cli_value:
        return cli_value
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    legacy = Path.home() / ".kaggle" / "kaggle.json"
    if legacy.exists():
        try:
            return json.loads(legacy.read_text())["username"]
        except (KeyError, json.JSONDecodeError):
            pass
    saved = load_manifest().get("username")
    if saved:
        return saved
    sys.exit("Kaggle username unknown: pass --username <you> once (it is then remembered), "
             "or set KAGGLE_USERNAME.")


# --------------------------------------------------------------------------- CLI calls
def kaggle_exe() -> list[str]:
    exe = shutil.which("kaggle")
    if exe is None:
        venv_exe = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
        if venv_exe.exists():
            exe = str(venv_exe)
    if exe is None:
        sys.exit("kaggle CLI not found: pip install kaggle, then `kaggle auth login`")
    return [exe]


def run_kaggle(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(kaggle_exe() + args, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed ({proc.returncode}):\n{proc.stdout}{proc.stderr}")
    return proc


STATUS_RE = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"')


def parse_status(text: str) -> str:
    """'user/k has status "KernelWorkerStatus.COMPLETE"' -> 'complete'."""
    m = STATUS_RE.search(text)
    return m.group(1).lower() if m else "unknown"


def kernel_status(kernel_id: str) -> tuple[str, str]:
    proc = run_kaggle(["kernels", "status", kernel_id], check=False)
    text = (proc.stdout + proc.stderr).strip()
    return parse_status(text), text


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
