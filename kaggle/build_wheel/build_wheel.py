"""Kaggle kernel: build PyBullet + gym-pybullet-drones wheels once, for reuse by every run.

PyBullet 3.2.7 has no Linux wheel for Python >= 3.12, so pip compiles it (about 15-30 min
with gcc). This kernel does that once in a Python 3.13 venv (the same version
kaggle/run_template/entry.py uses) and leaves the wheels in /kaggle/working/wheels/.

Push it with ``python scripts/kaggle_launch.py --build-wheel``. Run kernels attach this
kernel's output as an input (``kernel_sources``), so there is nothing to upload by hand.
To publish the wheels as a private Dataset instead (optional; only needed if you want them
to outlive this kernel), see kaggle/README.md.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

PY_VERSION = "3.13"  # must match kaggle/run_template/entry.py
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
PYBULLET_SRC = "pybullet==3.2.7"
GPD_SRC = ("gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git"
           "@410c2395947fb850cfcdf7a2b7f17be0eac44a7e")
WORK = Path(os.environ.get("SR_KAGGLE_ROOT", "/kaggle")) / "working"  # env var: rehearsal off Kaggle
OUT = WORK / "wheels"
VENV = Path("/tmp/sr-build/venv")
T0 = time.time()


def sh(cmd: list) -> None:
    print(f"[build {time.time() - T0:7.1f}s] $ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def uv() -> list[str]:
    if shutil.which("uv"):
        return ["uv"]
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    return [sys.executable, "-m", "uv"]


def main() -> None:
    print(f"system python {sys.version.split()[0]}, {platform.platform()}, {os.cpu_count()} CPUs", flush=True)
    missing = [c for c in ("cc", "c++") if shutil.which(c) is None]
    if missing:
        sys.exit(f"no {' / '.join(missing)} compiler on PATH; PyBullet needs gcc and g++ "
                 "(Kaggle's image has both; elsewhere: apt install build-essential)")
    OUT.mkdir(parents=True, exist_ok=True)
    uvc = uv()
    sh([*uvc, "venv", "--clear", "--seed", "--python", PY_VERSION, VENV])  # --seed: include pip
    py = VENV / "bin" / "python"
    sh([py, "-m", "pip", "install", "-q", "--upgrade", "pip", "wheel", "setuptools"])
    t = time.time()
    sh([py, "-m", "pip", "wheel", "--no-deps", "-w", OUT, PYBULLET_SRC])
    t_pybullet = time.time() - t
    sh([py, "-m", "pip", "wheel", "--no-deps", "-w", OUT, GPD_SRC])

    # Check that the wheels install and import in a clean env, the same way entry.py will do it.
    wheels = sorted(str(p) for p in OUT.glob("*.whl"))
    sh([*uvc, "pip", "install", "--python", py, "torch", "--index-url", TORCH_INDEX])
    sh([*uvc, "pip", "install", "--python", py, *wheels])
    sh([py, "-c", "import pybullet, gym_pybullet_drones, torch; print('import OK', torch.__version__)"])

    info = {"python": subprocess.run([py, "-c", "import sys; print(sys.version.split()[0])"],
                                     capture_output=True, text=True, check=True).stdout.strip(),
            "wheels": [Path(w).name for w in wheels], "pybullet_build_s": round(t_pybullet, 1),
            "total_s": round(time.time() - T0, 1), "built": time.ctime()}
    (OUT / "BUILD_INFO.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
