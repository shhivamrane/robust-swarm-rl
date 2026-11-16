# Kaggle kernels

Two kernel types live here. You normally never push them by hand:
`scripts/kaggle_launch.py` fills in the username and pushes them.

| Folder | What it is |
|---|---|
| `build_wheel/` | Run **once**. Compiles PyBullet 3.2.7 and gym-pybullet-drones into Python 3.13 wheels (~15-30 min) and leaves them in its output `wheels/`. |
| `run_template/` | `entry.py` is the template for every training kernel. The launcher pastes in the run spec and a base64 bundle of the repo code. `kernel-metadata.json` here is only a reference copy of what the launcher generates. |

## How the wheels reach the run kernels

Each run kernel lists `<you>/sr-build-wheel` under `kernel_sources`, so Kaggle mounts that
kernel's output under `/kaggle/input/`. `entry.py` searches `/kaggle/input/` for the two
wheels. If none is found it compiles PyBullet itself (slower but still works).

### Optional: publish the wheels as a private Dataset

Kernel output is fine for this project. To keep the wheels as a Dataset instead:

```bash
kaggle kernels output <you>/sr-build-wheel -p wheels_ds        # download the wheels
kaggle datasets init -p wheels_ds                              # creates dataset-metadata.json
# edit wheels_ds/dataset-metadata.json: "title": "sr-wheels", "id": "<you>/sr-wheels"
kaggle datasets create -p wheels_ds                            # private by default
python scripts/kaggle_launch.py configs/smoke.yaml --no-wheel-kernel --wheel-dataset <you>/sr-wheels
```

## Why a Python 3.13 venv

gym-pybullet-drones (pinned commit) needs Python >= 3.12. Kaggle's image Python version
changes over time, so both kernels create their own 3.13 venv with `uv` (a few seconds;
uv downloads a standalone Python). The wheel tag (`cp313`) then always matches.
