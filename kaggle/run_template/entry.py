"""Kaggle kernel entry point for one training run (one config x one seed), or one evaluation.

Do not push this file directly. ``scripts/kaggle_launch.py`` copies it, fills in RUN_SPEC
(what to run) and PAYLOAD (the repo code, plus a run directory when resuming), and pushes
the copy as a private CPU script kernel.

What it does on Kaggle:
1. Unpacks the code to /tmp/sr (NOT /kaggle/working, so it is not saved as output).
2. Creates a Python 3.13 venv with uv. Kaggle's own Python may be older; gym-pybullet-drones
   needs >= 3.12, and pinning the version keeps the prebuilt PyBullet wheel usable.
3. Installs CPU torch, the PyBullet + gym-pybullet-drones wheels from the attached
   ``sr-build-wheel`` kernel output (or compiles them, ~20 min, if none is attached), then
   this project.
4. Reads WANDB_API_KEY from Kaggle Secrets. Without it W&B runs offline and the files are
   synced later with ``kaggle_fetch.py --wandb-sync``.
5. Optionally runs the speed benchmark, then scripts/train.py writing to
   /kaggle/working/runs/<run_name>/, plus /kaggle/working/kernel_info.json.
   Eval mode (RUN_SPEC["mode"] == "eval", M6): instead of training, runs scripts/attack_eval.py
   once per stage on the embedded trained model, writing /kaggle/working/runs/<run_name>/<stage>/
   and a status.json saying which stages finished.

Local test mode: set SR_KAGGLE_LOCAL=<dir> to use <dir>/working and <dir>/tmp and the
current interpreter, skipping all installs (tests/test_kaggle.py does this).
Rehearsal mode: set SR_KAGGLE_ROOT=<dir> to use <dir>/working and <dir>/input instead of
/kaggle/... but otherwise do everything, installs included (for a Linux box or WSL).
"""

from __future__ import annotations

import base64
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RUN_SPEC = "__RUN_SPEC__"
PAYLOAD = "__PAYLOAD__"

PY_VERSION = "3.13"  # must match kaggle/build_wheel/build_wheel.py
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
PYBULLET_SRC = "pybullet==3.2.7"
GPD_SRC = ("gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git"
           "@410c2395947fb850cfcdf7a2b7f17be0eac44a7e")

LOCAL = os.environ.get("SR_KAGGLE_LOCAL")
KROOT = Path(LOCAL or os.environ.get("SR_KAGGLE_ROOT", "/kaggle"))
WORK, INPUT = KROOT / "working", KROOT / "input"
TMP = Path(LOCAL, "tmp") if LOCAL else Path("/tmp/sr")
T0 = time.time()


def log(msg: str) -> None:
    print(f"[entry {time.time() - T0:7.1f}s] {msg}", flush=True)


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def machine_info() -> dict:
    info = {"system_python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        info["cpu_model"] = next(ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines()
                                 if ln.startswith("model name"))
        mem = Path("/proc/meminfo").read_text().splitlines()[0]
        info["mem_total_gb"] = round(int(mem.split()[1]) / 1e6, 1)
    except (OSError, StopIteration, ValueError, IndexError):
        pass
    try:
        info["sched_affinity"] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    return info


def unpack(payload: str, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")


def uv() -> list[str]:
    if shutil.which("uv"):
        return ["uv"]
    if not getattr(uv, "_installed", False):
        sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
        uv._installed = True  # type: ignore[attr-defined]
    return [sys.executable, "-m", "uv"]


def make_venv() -> str:
    venv = TMP / "venv"
    sh([*uv(), "venv", "--clear", "--python", PY_VERSION, venv])
    return str(venv / "bin" / "python")


def uv_install(py: str, *args: str) -> None:
    sh([*uv(), "pip", "install", "--python", py, *args])


def find_wheels() -> list[str]:
    """PyBullet / gym-pybullet-drones wheels from any attached input (kernel output or Dataset)."""
    if not INPUT.exists():
        return []
    tag = "cp" + PY_VERSION.replace(".", "")
    found = {}
    for whl in sorted(INPUT.rglob("*.whl")):
        n = whl.name.lower()
        if n.startswith("pybullet-") and tag in n:
            found["pybullet"] = str(whl)
        elif n.startswith("gym_pybullet_drones-"):
            found["gpd"] = str(whl)
    return list(found.values()) if len(found) == 2 else []


def install(py: str, code: Path) -> dict:
    uv_install(py, "torch", "--index-url", TORCH_INDEX)  # CPU build first, so nothing pulls CUDA torch
    wheels = find_wheels()
    if wheels:
        log(f"using prebuilt wheels: {wheels}")
        uv_install(py, *wheels)
    else:
        log("WARNING: no prebuilt PyBullet wheel attached; compiling from source (~20 min). "
            "Run the sr-build-wheel kernel once to avoid this.")
        uv_install(py, PYBULLET_SRC, GPD_SRC)
    uv_install(py, str(code))
    check = "import sys, torch, pybullet, gym_pybullet_drones; print(sys.version.split()[0], torch.__version__)"
    out = subprocess.run([py, "-c", check],
                         capture_output=True, text=True, check=True).stdout.split()
    return {"venv_python": out[0], "torch": out[1], "prebuilt_wheels": bool(wheels)}


def wandb_env(train_args: list[str]) -> tuple[dict, str]:
    if "--wandb" in train_args:
        return {}, train_args[train_args.index("--wandb") + 1]
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

        key = UserSecretsClient().get_secret("WANDB_API_KEY")
        if key:
            return {"WANDB_API_KEY": key}, "online"
    except Exception as e:  # noqa: BLE001 - any failure just means "no secret"
        log(f"no WANDB_API_KEY secret ({type(e).__name__}); W&B will run offline")
    return {}, "offline"


def run_eval(py: str, code: Path, spec: dict, run_dir: Path, env: dict) -> int:
    """Each stage: attack_eval.py on the embedded model; outputs in run_dir/<stage>/."""
    model = TMP / "payload" / "models" / spec["model"]
    run_dir.mkdir(parents=True, exist_ok=True)
    status = {"kind": "eval", "model": spec["model"], "complete": False, "stages": {}}
    rc_all = 0
    for st in spec["stages"]:
        args = list(st["args"])
        if "--attacks" in args:  # grid paths are relative to the repo
            i = args.index("--attacks") + 1
            args[i] = str(code / args[i])
        if "--workers" not in args:
            args += ["--workers", str(os.cpu_count() or 4)]
        cmd = [py, code / "scripts" / "attack_eval.py", "--runs", model, "--out-root", run_dir,
               "--name", st["name"], *args]
        t = time.time()
        rc = subprocess.run([str(c) for c in cmd], env=env, cwd=WORK, check=False).returncode
        status["stages"][st["name"]] = {"returncode": rc, "t_s": round(time.time() - t, 1)}
        rc_all = rc_all or rc
        (run_dir / "status.json").write_text(json.dumps(status, indent=2))
    status["complete"] = rc_all == 0
    (run_dir / "status.json").write_text(json.dumps(status, indent=2))
    return rc_all


def main() -> int:
    spec = json.loads(RUN_SPEC)
    name, seed = spec["run_name"], spec["seed"]
    info = {"run_name": name, "seed": seed, "spec": spec, "machine": machine_info(), "started": time.ctime()}
    log(f"run {name}: {json.dumps(info['machine'])}")
    WORK.mkdir(parents=True, exist_ok=True)

    unpack(PAYLOAD, TMP / "payload")
    code = TMP / "payload" / "code"
    run_dir = WORK / "runs" / name
    resume = (TMP / "payload" / "run").exists()
    if resume:
        shutil.copytree(TMP / "payload" / "run", run_dir, dirs_exist_ok=True)
        log(f"resuming from embedded run dir -> {run_dir}")

    rc = 1
    try:
        if LOCAL:
            py = sys.executable
            info["install"] = {"venv_python": sys.version.split()[0], "local_test": True}
        else:
            py = make_venv()
            info["install"] = install(py, code)
        info["t_setup_s"] = round(time.time() - T0, 1)
        log(f"setup done: {info['install']}")

        train_args = list(spec["train_args"])
        extra_env, wandb_mode = wandb_env(train_args)
        info["wandb_mode"] = wandb_mode
        env = {**os.environ, **extra_env, "PYTHONUNBUFFERED": "1", "WANDB_SILENT": "true"}

        if spec.get("benchmark_args") is not None:
            t = time.time()
            sh([py, code / "scripts" / "benchmark_speed.py", *spec["benchmark_args"],
                "--out", WORK / "benchmark.json"], env=env, cwd=WORK)
            info["t_benchmark_s"] = round(time.time() - t, 1)

        if spec.get("mode") == "eval":
            t = time.time()
            rc = run_eval(py, code, spec, run_dir, env)
            info["t_train_s"] = round(time.time() - t, 1)  # time spent evaluating
            info["train_returncode"] = rc
            return rc

        cmd = [py, code / "scripts" / "train.py", *train_args, "--seed", str(seed),
               "--run-root", WORK / "runs", "--run-name", name]
        if "--wandb" not in train_args:
            cmd += ["--wandb", wandb_mode]
        if resume:
            cmd.append("--resume")
        t = time.time()
        rc = subprocess.run([str(c) for c in cmd], env=env, cwd=WORK, check=False).returncode
        info["t_train_s"] = round(time.time() - t, 1)
        info["train_returncode"] = rc
    finally:
        info["t_total_s"] = round(time.time() - T0, 1)
        (WORK / "kernel_info.json").write_text(json.dumps(info, indent=2))
        log(f"finished with return code {rc}; total {info['t_total_s']} s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
