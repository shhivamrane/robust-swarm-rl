# PLAN.md

Five-week build plan, starting **Sun 29 Nov 2026**. Derived from [RESEARCH.md](RESEARCH.md). Tick boxes as work is finished (see CLAUDE.md).

| Week | Dates | Milestones |
|---|---|---|
| W1 | 29 Nov – 5 Dec | M1, M2, M3 |
| W2 | 6 – 12 Dec | M4 (baseline 5-seed runs going on Kaggle in parallel) |
| W3 | 13 – 19 Dec | M5 |
| W4 | 20 – 26 Dec | M6 |
| W5 | 27 Dec – 2 Jan | M7, M8 |

**Gates.** M1 decides the testbed: if PyBullet gives under ~2M env steps per 12 h Kaggle session for 2 drones, the full sweep moves to MPE `simple_spread` and PyBullet is kept for a smaller confirmation run plus GIFs. M3's Kaggle smoke test must pass before any multi-seed launch.

## M0 — Kickoff (done before W1)

- [x] CLAUDE.md, PLAN.md, README stub
- [x] Repo skeleton, pyproject.toml, .gitignore
- [x] git init + first commit

## M1 — Environment setup + speed benchmark (W1)

Tasks
- [ ] `scripts/setup_env.sh`: install gym-pybullet-drones (learnsyslab, from GitHub) into Python 3.10, plus CPU torch, wandb, gymnasium, numpy, matplotlib, imageio, pytest
- [ ] `envs/swarm_env.py`: wrapper over the multi-drone hover aviary, N = 2 (configurable up to 4), kinematic obs, per-agent obs slices, optional neighbour relative positions
- [ ] Explicit obs-index map (own GPS position, own velocity, neighbour positions) in a docstring and `docs/obs_layout.md`
- [ ] `obs_perturbation(obs, info, t) -> obs` hook, identity by default; reward/termination use true state
- [ ] `scripts/benchmark_speed.py`: steps/sec for N ∈ {2,3,4} × {1, 4} vector envs, policy forward cost; table + `results/benchmark.json` + "steps per 12 h session" estimate
- [ ] `envs/mpe_env.py`: PettingZoo MPE `simple_spread` with the same interface
- [ ] `tests/test_env.py`: shapes, hook applied, reward unaffected by perturbation

Acceptance
- [ ] `pytest` passes locally
- [ ] Benchmark table produced; **testbed decision (PyBullet vs MPE) recorded here**

## M2 — Baseline PPO (W1)

Tasks
- [ ] `algos/ppo.py`: CleanRL-style continuous PPO, parameter sharing across drones, optional centralised value
- [ ] Obs normalisation with saved running stats; both normalised and physical views available
- [ ] Hooks: `perturb_fn` (rollout obs) and `extra_loss_fn(batch, policy)` (added to loss)
- [ ] Checkpoint every K updates (model, normaliser, config, RNG state) + `--resume`
- [ ] W&B logging (project `swarm-robust`, offline fallback): return, success rate, crashes, mean position error, SPS
- [ ] `scripts/train.py --env {pybullet,mpe} --n-drones --total-steps --seed --defence none --smoke`

Acceptance
- [ ] `--smoke` run completes in < 2 min
- [ ] ~200k-step 2-drone run shows increasing return; hyperparameters chosen to match M1 throughput

## M3 — Kaggle pipeline + smoke test (W1, may spill into W2)

Tasks
- [ ] `kaggle/build_wheel/`: kernel building the PyBullet + gym-pybullet-drones wheel; instructions to publish as a private Dataset
- [ ] `kaggle/run_template/`: `kernel-metadata.json` (script, private, CPU, internet on, dataset sources) + entry script (install, W&B key from Kaggle Secrets, run train.py from JSON args, write to `/kaggle/working`)
- [ ] `scripts/kaggle_launch.py` (one kernel per (config, seed) from sweep YAML, unique slugs), `kaggle_status.py`, `kaggle_fetch.py`
- [ ] README troubleshooting: auth, PyBullet build errors, internet toggle, 12 h limit + `--resume`

Acceptance
- [ ] 2-minute `--smoke` kernel runs on Kaggle and produces expected output files
- [ ] 5 seeds × vanilla PPO (2 drones) launched with a step budget that fits in ~10 h

## M4 — Attack library + detector (W2)

Tasks
- [ ] Common interface: `reset(episode_seed)`, `__call__(obs_true, info, t, policy) -> obs_perturbed`, `targets ∈ {"one","all"}`
- [ ] Gaussian noise (normalised σ)
- [ ] FGSM and PGD l_inf, ε ∈ {0.05, 0.1, 0.15, 0.2}; MAD-style KL objective and critic-value objective
- [ ] Naive GPS step (random onset, fixed offset, own-position slice only)
- [ ] Stealthy GPS ramp: |ḃ| ≤ rate (0.02-2 m/s), cap 10-60 m, constant and back-loaded profiles, fixed or harm-seeking direction, physical units then re-normalised
- [ ] Swarm-wide RigidShift: common ramp on all own-GPS slices, consistent with neighbour positions received
- [ ] Byzantine neighbour: corrupt only the liar's position as seen in OTHER drones' obs (bounded offset or ramp); bounds stated as a design choice
- [ ] Chi-square innovation detector, threshold at 1% false alarm on clean rollouts; alarm times logged
- [ ] `scripts/attack_eval.py`: per-episode CSV (return, success, crashes, min inter-drone distance, position error, detected, time-to-detect)
- [ ] Tests: ramp respects rate and cap; GPS attacks only touch intended slices; reward uses true state

Acceptance
- [ ] All tests pass
- [ ] Vulnerability table for the vanilla baseline across all attacks

## M5 — Defences (W3)

Tasks
- [ ] `noise`: Gaussian obs augmentation (σ configurable)
- [ ] `pgd_at`: PGD l_inf during rollouts with probability p; ε scheduled 0 → target over first 30% of training
- [ ] `sa_reg`: PGD-found δ maximising KL(π(·|s) ‖ π(·|s+δ)); add κ·KL to loss; ε scheduled
- [ ] (stretch, flag) `ramp_aug`: training on randomly sampled GPS ramps
- [ ] Measure per-update overhead of each defence vs vanilla; set step budgets; write `configs/defences.yaml`
- [ ] Smoke tests for each defence

Acceptance
- [ ] Each defence passes `--smoke`
- [ ] 5 seeds × each defence launched on Kaggle (or exact commands given) and fitting in CPU sessions

## M6 — Evaluation sweep (W4)

Tasks
- [ ] `configs/eval_sweep.yaml`: defences × 5 seeds × attacks {none, gaussian, fgsm, pgd ε-grid, gps_step, gps_ramp rate {0.05,0.2,0.5,1,2} × cap {10,30,60} × {constant, backloaded}, rigid_shift, byzantine} × targets {one, all}, 50 episodes each, unseen attack seeds
- [ ] CPU-time estimate first; split across Kaggle kernels
- [ ] `scripts/aggregate.py` → `results/summary.parquet`: mean ± std, median/IQR, success, crash rate, worst-case l_inf, worst-case physical, detection rate, mean time-to-detect
- [ ] Bootstrap 95% CIs on robustness gain over vanilla per attack family (H1)
- [ ] If scope was reduced, run on MPE too and label every result by env

Acceptance
- [ ] Headline table printed
- [ ] Plain verdict on H1, H2, H3: supported / unsupported / inconclusive

## M7 — Figures + GIFs (W5)

Tasks
- [ ] Return/success vs PGD ε per defence
- [ ] Success vs ramp rate + rate × cap heatmap per defence (key mismatch figure)
- [ ] Grouped bars: worst-case l_inf vs worst-case physical per defence
- [ ] One-of-N vs all-N comparison
- [ ] Impact vs detectability scatter
- [ ] Training curves per defence
- [ ] 3 side-by-side PyBullet GIFs (clean, PGD, stealthy ramp) on the best defence, spoofed vs true position drawn; each < 8 MB in `media/`

Acceptance
- [ ] Figures in `figures/` as PDF + PNG, colour-blind-safe, consistent defence colours, CIs shown

## M8 — README + report (W5)

Tasks
- [ ] README rewrite: TL;DR + headline, GIF, motivation, threat-model table with sources, method, results, limitations, reproduction commands, citations
- [ ] `report/report.md` (4-6 page arXiv-style): abstract → future work
- [ ] `CITATION.cff`, MIT `LICENSE`
- [ ] 5 accurate SOP/resume bullets

Acceptance
- [ ] `pytest` passes; fresh clone runs the `--smoke` pipeline
- [ ] PLAN.md fully ticked, committed, tagged `v1.0`

## Decisions log

- 2026-11-16: `Research.md` renamed to `RESEARCH.md` so references work on case-sensitive filesystems (Kaggle/Linux).
