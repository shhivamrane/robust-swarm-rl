# CLAUDE.md

Guidance for Claude Code (and humans) working in this repo. Read this, then `PLAN.md`, before doing anything.

## Project goal

**"Does l_inf robustness protect drone swarms from realistic GPS spoofing? A threat-model mismatch study."**

Train a 2-4 drone parameter-shared PPO swarm in gym-pybullet-drones (learnsyslab/gym-pybullet-drones). Harden it with standard l_inf defences, then evaluate how those defences hold up against physically realistic, rate-limited GPS spoofing and a Byzantine neighbour, measuring both damage and detectability.

- **Defences:** vanilla PPO, Gaussian-noise augmentation, PGD adversarial training, SA-PPO-style KL smoothness regulariser (via PGD, no auto_LiRPA). Stretch: ramp-augmented training.
- **Attacks:** FGSM, PGD, naive GPS step, stealthy GPS ramp (rate 0.02-2 m/s, cap 10-60 m, constant and back-loaded), swarm-wide common shift (RigidShift-style, 2-20 cm/s), Byzantine neighbour. Each with 1-of-N and all-N compromise. Stretch: learned rate-constrained PPO adversary.
- **Detectability:** per-drone chi-square innovation detector (threshold calibrated to 1% false alarms on clean rollouts); report detection rate and time-to-detect next to damage.
- **Hypotheses:** H1 l_inf defences help against PGD much more than against ramps; H2 one compromised drone degrades the whole swarm; H3 the most damaging ramps are the least detectable.
- **Fallback testbed:** PettingZoo MPE `simple_spread` (PyTorch path, no JAX) behind the same env interface, used if PyBullet throughput is under ~2M steps per 12 h Kaggle session.

The full literature review, threat parameters with sources, and milestone prompts live in **[RESEARCH.md](RESEARCH.md)**. Treat it as the source of truth for scope and parameter values; cite it rather than inventing numbers.

## Constraints

- **Compute:** Kaggle free tier via the Kaggle CLI. CPU sessions, ~4 vCPU, 12 h hard limit, **one seed per kernel**. No local GPU. PyBullet gains nothing from a GPU.
- **Python ≥ 3.12** (3.13 locally). RESEARCH.md says 3.10, but that is out of date: gym-pybullet-drones (pinned to commit `410c239`) now requires ≥ 3.12. PyBullet has no wheel for 3.12+, so pip compiles it, with gcc on Kaggle/Linux and MSVC Build Tools on Windows. M3 builds the wheel once on Kaggle and stores it as a Dataset.
- **Keep the venv outside OneDrive** (default `~/.venvs/robust-swarm-rl`). The repo lives in a OneDrive-synced folder, and syncing a venv makes pip crawl.
- **PPO:** CleanRL-style single-file PyTorch (`src/swarm_robust/algos/ppo.py`), so attacks and regularisers can be injected easily. SB3 only for sanity-checking baselines.
- **Logging:** Weights & Biases, project `swarm-robust`; fall back to offline mode when `WANDB_API_KEY` is not set.
- **Seeds:** 5 seeds per config. Report mean ± std and median/IQR; call results preliminary.
- **Version control:** git/GitHub. Commit after each milestone.
- **Reward and termination always use the TRUE state**, never the perturbed observation.

## Coding conventions

- Type hints on all public functions. Small, single-purpose functions.
- Config via a `@dataclass` per script, populated from CLI args (e.g. `tyro` or `argparse` mirroring the dataclass fields). No hidden globals.
- **Every script supports `--smoke`**: a run that finishes in under 2 minutes on a laptop CPU and exercises the full code path.
- **Seeds everywhere:** Python `random`, NumPy, PyTorch, env reset, and attack RNGs are all seeded from the config. Attack evaluation uses seeds disjoint from training.
- No notebooks, except Kaggle entrypoints under `kaggle/` if needed.
- Attacks on l_inf work in *normalised* observation space; GPS attacks work in *physical metres* and are re-normalised. Keep both views available.
- Obs-index layout (own position / own velocity / neighbour positions) is documented in `docs/obs_layout.md` once M1 creates it. Attacks must only touch the slices they claim to.
- Outputs go to `results/` (gitignored). Figures to `figures/`, GIFs to `media/` (each GIF < 8 MB).
- Tests in `tests/` with `pytest`. Keep them fast; anything slow goes behind `--smoke`-sized settings.

## Directory layout

```
robust-swarm-rl/
├── CLAUDE.md            # this file
├── RESEARCH.md          # research report + build plan (source of truth for scope)
├── PLAN.md              # milestones, tasks, acceptance checks (keep checkboxes current)
├── README.md            # public-facing description (stub until M8)
├── pyproject.toml       # package metadata, deps, pytest/ruff config
├── src/swarm_robust/
│   ├── envs/            # swarm_env.py (PyBullet wrapper), mpe_env.py (fallback), obs perturbation hook
│   ├── algos/           # ppo.py (CleanRL-style, parameter-shared, perturb_fn / extra_loss_fn hooks)
│   ├── attacks/         # gaussian, fgsm, pgd, gps_step, gps_ramp, rigid_shift, byzantine, detector
│   ├── defences/        # noise, pgd_at, sa_reg, ramp_aug
│   ├── eval/            # attack evaluation, aggregation, statistics
│   └── utils/           # seeding, config, logging, checkpointing, obs normalisation
├── scripts/             # CLI entrypoints: train.py, benchmark_speed.py, attack_eval.py, kaggle_*.py, aggregate.py
├── kaggle/              # build_wheel/ and run_template/ kernels (kernel-metadata.json + entry script)
├── configs/             # sweep YAMLs (defences.yaml, eval_sweep.yaml)
├── tests/               # pytest suite
├── docs/                # obs_layout.md and other notes (from M1)
└── results/             # run outputs, checkpoints, CSVs (gitignored)
```

## How to run

### Locally (Windows / Linux, Python ≥ 3.12)

```bash
bash scripts/setup_env.sh                          # venv at ~/.venvs/robust-swarm-rl, compiles PyBullet
source ~/.venvs/robust-swarm-rl/Scripts/activate   # Linux/macOS: .../bin/activate
pytest
python scripts/benchmark_speed.py --smoke          # env throughput
python scripts/train.py --env pybullet --n-drones 2 --seed 0 --defence none --smoke   # < 1 min
python scripts/train.py --env pybullet --n-drones 2 --seed 0 --total-steps 200000     # ~12 min locally
python scripts/train.py ... --resume          # continue from results/runs/<run>/checkpoints/latest.pt
python scripts/train.py --defence pgd_at --eps 0.5 --smoke                         # defences: none noise pgd_at sa_reg ramp_aug
python scripts/benchmark_defences.py --smoke                                       # per-update overhead of each defence
python scripts/attack_eval.py --smoke                                               # attack + detector pipeline, < 1 min
python scripts/attack_eval.py --runs results/runs/<run> --attacks configs/attacks_m4.yaml --episodes 20 --name <name>
python scripts/aggregate.py --smoke                                                 # M6 aggregation on synthetic data
python scripts/aggregate.py                      # results/runs/eval_*/ -> results/summary.parquet + aggregate.md
python scripts/make_figures.py [--smoke]         # M7 figures -> figures/*.pdf + *.png (from summary_seeds.parquet)
python scripts/make_gifs.py [--smoke]            # M7 PyBullet GIFs (vanilla vs PGD-AT) -> media/*.gif
```

Attacks: `swarm_robust.attacks.make_attack(name, **params)`, with the interface, design choices and scale decision in `docs/attacks.md`. Outputs go to `results/attack_eval/<name>/` (`episodes.csv`, `summary.md`). Envs are created with `swarm_robust.envs.make_env("pybullet" | "mpe", n_agents=N)`. The observation layout is in `docs/obs_layout.md`. The PyBullet env takes a 3-D velocity action and uses an `exp` distance reward (see the decisions log in PLAN.md). Env settings can be overridden with `--env-kwargs '{"reward_type": "upstream"}'`. Trained policies load with `swarm_robust.algos.ppo.load_policy(ckpt_dir)`, and `swarm_robust.eval.rollout.evaluate` runs them, optionally under an attack.

### On Kaggle (from M3)

1. `pip install -e ".[kaggle]"`, then `kaggle auth login`. Add `WANDB_API_KEY` as a Kaggle Secret (optional; without it runs log offline and `kaggle_fetch.py --wandb-sync` uploads them later).
2. `python scripts/kaggle_launch.py --build-wheel --username <you>` once. It compiles PyBullet into cp313 wheels. Run kernels attach its output via `kernel_sources` (a private Dataset is optional; see `kaggle/README.md`).
3. `python scripts/kaggle_launch.py configs/<sweep>.yaml` pushes one private CPU kernel per (run, seed), named `sr-<sweep>-<run>-s<seed>`. Each embeds the current repo code as a base64 bundle, so no GitHub push is needed. Each kernel makes its own Python 3.13 venv with uv. Kaggle allows 5 concurrent CPU sessions; `--max-active 5` queues larger sweeps (pushes as slots free up; already running/complete runs are skipped). M6: `kaggle_launch.py configs/eval_sweep.yaml --max-active 5` pushes one eval kernel per trained model (`kind: eval` sweeps embed `results/runs/<model>_s<seed>` and run `attack_eval.py` per stage); fetch lands in `results/runs/eval_<defence>_s<seed>/{main,long}/`.
4. `python scripts/kaggle_status.py [--watch 300]` polls; `python scripts/kaggle_fetch.py` downloads into `results/runs/<run_name>/` (kernel log and `kernel_info.json` under `kaggle/`). Local launch state is `results/kaggle/manifest.json`.
5. Runs use `--time-limit-h 11` and stop cleanly with `status.json: complete=false`. Then fetch and `kaggle_launch.py <sweep>.yaml --resume --seeds <s>` (embeds the fetched checkpoint).
6. Rehearse off Kaggle: `SR_KAGGLE_ROOT=/tmp/k python3 entry.py` runs a generated kernel with all installs on any Linux/WSL box; `SR_KAGGLE_LOCAL=<dir>` skips installs (used by `tests/test_kaggle.py`).

## Rules for Claude

- **When you finish a task, tick its checkbox in `PLAN.md`** (and note anything deferred or changed). Do this in the same commit as the work.
- Work one milestone at a time. Don't start the next milestone unless asked.
- Treat M1's throughput benchmark and M3's Kaggle smoke test as gates: if they fail, stop and report rather than pushing ahead.
- Do not cut the evaluation sweep to make room for a fancier defence.
- Report results honestly: failed runs, inconclusive hypotheses and reduced scope are stated plainly.
- The user is new to this kind of codebase: explain briefly what new files are for.
