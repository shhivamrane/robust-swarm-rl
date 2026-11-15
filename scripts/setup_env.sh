#!/usr/bin/env bash
# Set up a Python >= 3.12 environment for robust-swarm-rl.
#
# Usage (from the repo root):
#   bash scripts/setup_env.sh                 # venv at ~/.venvs/robust-swarm-rl
#   VENV=/some/path bash scripts/setup_env.sh # custom venv location
#   bash scripts/setup_env.sh --no-venv       # current interpreter (e.g. on Kaggle)
#
# Notes
# * gym-pybullet-drones needs Python >= 3.12. PyBullet has no wheel for that, so pip
#   compiles it (5-15 min): Linux needs gcc (`apt install build-essential`), Windows needs
#   "Visual Studio Build Tools" with the C++ workload.
# * Keep the venv OUTSIDE OneDrive/Dropbox folders; syncing thousands of files makes pip
#   crawl. That is why the default is ~/.venvs/ rather than ./.venv.
set -euo pipefail

VENV="${VENV:-$HOME/.venvs/robust-swarm-rl}"
USE_VENV=1
[[ "${1:-}" == "--no-venv" ]] && USE_VENV=0

if [[ $USE_VENV -eq 1 ]]; then
  if command -v py >/dev/null 2>&1; then
    PY_BOOT="py -3.13"          # Windows launcher; 3.12 also works
  else
    PY_BOOT="python3"
  fi
  $PY_BOOT -m venv "$VENV"
  if [[ -f "$VENV/Scripts/python.exe" ]]; then PY="$VENV/Scripts/python"; else PY="$VENV/bin/python"; fi
else
  PY=python
fi

"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 12):
    sys.exit(f"Python >= 3.12 required, found {sys.version.split()[0]}")
EOF

"$PY" -m pip install --upgrade pip
# CPU-only torch: much smaller download, and PyBullet gains nothing from a GPU.
"$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -e ".[pybullet,mpe,dev]"

"$PY" -c "import pybullet, gym_pybullet_drones, mpe2, torch; print('setup OK, torch', torch.__version__)"
echo "Activate with: source \"$VENV/Scripts/activate\"  (Linux/macOS: $VENV/bin/activate)"
