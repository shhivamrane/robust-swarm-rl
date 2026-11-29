# PLAN.md

Build plan derived from [RESEARCH.md](RESEARCH.md). Self-paced: milestones are done in order with no fixed dates (the five-week schedule in RESEARCH.md is not binding). Tick boxes as work is finished (see CLAUDE.md).

Order: M1 → M2 → M3 → M4 (baseline 5-seed runs can train on Kaggle meanwhile) → M5 → M6 → M7 → M8.

**Gates.** M1 decides the testbed: if PyBullet gives under ~2M env steps per 12 h Kaggle session for 2 drones, the full sweep moves to MPE `simple_spread` and PyBullet is kept for a smaller confirmation run plus GIFs. M3's Kaggle smoke test must pass before any multi-seed launch.

## M0 — Kickoff

- [x] CLAUDE.md, PLAN.md, README stub
- [x] Repo skeleton, pyproject.toml, .gitignore
- [x] git init + first commit

## M1 — Environment setup + speed benchmark

Tasks
- [x] `scripts/setup_env.sh`: install gym-pybullet-drones (learnsyslab, from GitHub, pinned commit) into Python ≥ 3.12, plus CPU torch, wandb, gymnasium, numpy, matplotlib, imageio, pytest
- [x] `envs/swarm_env.py`: wrapper over the multi-drone hover aviary, N = 2 (configurable up to 4), kinematic obs, per-agent obs slices, optional neighbour positions (absolute broadcast frame; see decisions log)
- [x] Explicit obs-index map (own GPS position, own velocity, neighbour positions) in a docstring and `docs/obs_layout.md`
- [x] `obs_perturbation(obs, info, t) -> obs` hook, identity by default; reward/termination use true state
- [x] `scripts/benchmark_speed.py`: steps/sec for N ∈ {2,3,4} × {1, 4} vector envs, policy forward cost; table + `results/benchmark.json` + "steps per 12 h session" estimate
- [x] `envs/mpe_env.py`: MPE `simple_spread` (Farama `mpe2`) with the same interface
- [x] `tests/test_env.py`: shapes, hook applied, reward unaffected by perturbation, layout matches true state, seeded reset; plus PyBullet flyability (scripted controller reaches targets) and spoof-drift (+0.3 m GPS offset → ~0.3 m true drift, other drone unaffected)

Acceptance
- [x] `pytest` passes locally
- [x] Benchmark table produced; **testbed decision (PyBullet vs MPE) recorded here**

**Result (21 tests pass; benchmark in `docs/benchmark_local.md`):** PyBullet, 2 drones, ≈ 8.5 M env steps / 12 h with one env and ≈ 22 M with 4 subprocess envs on the laptop (noisy, P/E cores). That is well above the ~2 M gate even allowing for a slower Kaggle CPU and PPO overhead. **Decision: PyBullet is the primary testbed**, starting at N = 2, with N = 3–4 also affordable. MPE remains the fallback/debug env. Re-measure on Kaggle in M3.

## M2 — Baseline PPO

Tasks
- [x] `algos/ppo.py`: CleanRL-style continuous PPO, parameter sharing across drones, optional centralised value
- [x] Obs normalisation with saved running stats; both normalised and physical views available
- [x] Hooks: `perturb_fn` (rollout obs) and `extra_loss_fn(batch, policy)` (added to loss)
- [x] Checkpoint every K updates (model, normaliser, config, RNG state) + `--resume`
- [x] W&B logging (project `swarm-robust`, offline fallback): return, success rate, crashes, mean position error, SPS. Every run also writes `progress.csv`, which is the source for figures.
- [x] `scripts/train.py --env {pybullet,mpe} --n-drones --total-steps --seed --defence none --smoke`

Acceptance
- [x] `--smoke` run completes in < 2 min
- [x] ~200k-step 2-drone run shows increasing return; hyperparameters chosen to match M1 throughput

**Result.** `--smoke` takes about 25 s (PyBullet) or 40 s (MPE, including W&B offline init). 30 tests pass, covering normaliser, vector envs, hooks, checkpoint/resume, centralised critic and CLI. 200k-step 2-drone baseline (`results/runs/pybullet_n2_200k_s0`, ~12 min at ~285 steps/s with 4 envs): training return 24 → 250. Deterministic eval over 10 episodes: return 250.5, **0 crashes**, final position error **0.14 m**, minimum pair distance 0.30 m. A scripted P-controller scores 302 / 0.017 m, so PPO is at ~83% of that ceiling and still improving. Success (all drones within 0.1 m at the end) is still 0/10, so the baseline needs a longer run.

Before the two fixes, the same 200k runs gave 0.54 m error with upstream's reward and 0.53 m with upstream's 4-D VEL action (runs kept under `results/runs/*upstreamreward*` and `*vel4*`).

**Suggested hyperparameters for full runs (M3):** `--total-steps 3000000 --num-envs 4 --num-steps 512` (batch 2048 swarm steps = 4096 agent samples), 4 minibatches, 10 epochs, lr 3e-4 annealed, γ 0.99, λ 0.95, ent 0. At the local ~285 steps/s that is about 3 h. Expect 3–6 h on Kaggle's 4 vCPUs, which fits in one 12 h session with room for `--resume`. Re-time on Kaggle in M3 before fixing the budget.

## M3 — Kaggle pipeline + smoke test

Tasks
- [x] `kaggle/build_wheel/`: kernel building the PyBullet + gym-pybullet-drones wheel; instructions to publish as a private Dataset (optional; run kernels attach the build kernel's output directly, see `kaggle/README.md`)
- [x] `kaggle/run_template/`: `kernel-metadata.json` (script, private, CPU, internet on, kernel/dataset sources) + entry script (Python 3.13 venv via uv, install, W&B key from Kaggle Secrets, run train.py from embedded JSON spec, write to `/kaggle/working`)
- [x] `scripts/kaggle_launch.py` (one kernel per (config, seed) from sweep YAML, unique slugs `sr-<sweep>-<run>-s<seed>`, `--resume` embeds the fetched checkpoint), `kaggle_status.py`, `kaggle_fetch.py`; sweeps `configs/smoke.yaml`, `configs/baseline.yaml`
- [x] README troubleshooting: auth, PyBullet build errors, internet toggle, W&B secret, 12 h limit + `--resume`
- [x] `--time-limit-h` in PPO/train.py: checkpoint and exit cleanly before Kaggle's 12 h kill; `status.json` records completeness
- [x] Offline tests (`tests/test_kaggle.py`): sweep parsing, payload, kernel folders, entry script end to end in local mode incl. resume

Acceptance
- [x] 2-minute `--smoke` kernel runs on Kaggle and produces expected output files
- [x] 5 seeds × vanilla PPO (2 drones) launched with a step budget that fits in ~10 h (3M steps, est. 2–2.5 h each; `configs/baseline.yaml`, kernels `sr-baseline-pybullet-n2-none-s{0..4}`, all 5 running concurrently on 2026-11-16)

**Result (smoke gate passed, 2026-11-16):** `sr-build-wheel` built the cp313 PyBullet wheel on Kaggle in about 4 min. The smoke kernel `sr-smoke-pybullet-n2-none-s0` then finished with status `complete`: setup 45 s with the prebuilt wheels, benchmark 133 s, training 17 s, return code 0. `kaggle_fetch.py` brought back `checkpoints/{latest,final}.pt`, `progress.csv`, `eval.json`, `status.json` (complete) and `config.json`, plus `kaggle/{benchmark.json, kernel_info.json, *.log}`. W&B ran offline because no secret was attached. Before Kaggle, both kernels were rehearsed end to end in WSL Linux (`SR_KAGGLE_ROOT`); that caught a missing `uv venv --clear` and a missing compiler check. Kaggle speed (`docs/benchmark_kaggle.md`): 2 drones × 4 envs ≈ 734 raw env steps/s (≈ 32M per 12 h), about 1.4× the laptop and far above the M1 gate. Estimated PPO speed is about 400 steps/s, so the baseline budget stays at 3M steps (≈ 2–2.5 h per seed).

**Baseline result (5 seeds, fetched 2026-11-16):** all 5 kernels `complete`, 2,998,272 steps each (1464 full rollouts of 2048; the last partial one is dropped). Measured Kaggle training speed is 445–522 steps/s (median per seed), so 3M steps took 1.6–1.9 h, faster than the 2–2.5 h estimate. Deterministic eval, 10 episodes per seed: return **324.4 ± 4.1** (mean ± std over seeds; median 326.0, range 317.5–328.4), final position error 0.007–0.015 m, **success 10/10 and 0 crashes/collisions on every seed**, min pair distance ≈ 0.47–0.49 m. This beats the scripted P-controller reference (302 / 0.017 m) from M2. Learning curves are similar across seeds (training return ≈ 290 at 0.5M, ≈ 315 at 1M, flat ≈ 320–326 from 2M). Checkpoints: `results/runs/baseline_pybullet_n2_none_s{0..4}/checkpoints/final.pt`; these are the M4 attack targets. Preliminary (one config, 10 eval episodes per seed).

## M4 — Attack library + detector

Tasks
- [x] Common interface: `reset(episode_seed)`, `__call__(obs_true, info, t, policy) -> obs_perturbed`, `targets ∈ {"one","all"}` (`attacks/base.py`; physical attacks double as the env's `obs_perturbation` hook, normalised ones take a `PolicyHandle`)
- [x] Gaussian noise (normalised σ)
- [x] FGSM and PGD l_inf, ε ∈ {0.05, 0.1, 0.15, 0.2}; MAD-style KL objective and critic-value objective
- [x] Naive GPS step (random onset, fixed offset, own-position slice only)
- [x] Stealthy GPS ramp: |ḃ| ≤ rate (0.02-2 m/s), cap 10-60 m, constant and back-loaded profiles, fixed or harm-seeking direction, physical units then re-normalised
- [x] Swarm-wide RigidShift: common ramp on all own-GPS slices, consistent with neighbour positions received
- [x] Byzantine neighbour: corrupt only the liar's position as seen in OTHER drones' obs (bounded offset or ramp); bounds stated as a design choice
- [x] Chi-square innovation detector, threshold at 1% false alarm on clean rollouts; alarm times logged (1% per clean *episode*; detector injects its own σ_pos 0.05 m / σ_vel 0.02 m/s noise, see docs/attacks.md)
- [x] `scripts/attack_eval.py`: per-episode CSV (return, success, crashes, min inter-drone distance, position error, detected, time-to-detect)
- [x] Tests: ramp respects rate and cap; GPS attacks only touch intended slices; reward uses true state (`tests/test_attacks.py`, 27 tests, plus detector FAR / step / slow-vs-fast ramp checks)

Acceptance
- [x] All tests pass (65)
- [x] Vulnerability table for the vanilla baseline across all attacks (`docs/vulnerability_vanilla.md`)

**Result (preliminary, 5 seeds × 45 attack configs × 20 episodes, 28 min locally):** clean success is 100% and the out-of-sample detector false-alarm rate is 1%. The l_inf attacks at the RESEARCH.md budgets barely hurt the vanilla policy: PGD at ε = 0.2 on all drones costs about 9% of return, with success ≥ 96%. Normalised ε is only a few cm of position. GPS attacks dominate. A 0.2 m step takes success to 0 but is caught at once. Harm-seeking ramps at ≥ 0.2 m/s crash 45–96% of episodes and are always detected within about 1 s. Back-loaded ramps delay detection 2.7–7.5×. The stealthy regime (RigidShift 2 cm/s, 0% detected; back-loaded 5 cm/s, 8–25%) still cuts success to 52% and 76–89%. H3 is not supported as stated: stealth costs damage in an 8 s hover. H2 has early support: one attacked drone raises the other's error about 10×, and a Byzantine liar hurts its observer more than itself. **Open for M5/M6:** whether to add larger ε (e.g. 0.5, 1.0) so PGD is a meaningful stress test, longer eval episodes for slow ramps, damage conditional on non-detection, and a neighbour-consistency detector for Byzantine lies.

## M5 — Defences

Tasks
- [x] `noise`: Gaussian obs augmentation (σ configurable; σ = 0.5)
- [x] `pgd_at`: PGD l_inf during rollouts with probability p; ε scheduled 0 → target over first 30% of training (PGD-KL, 10 steps, p = 0.5 per env and step, ε = 0.5)
- [x] `sa_reg`: PGD-found δ maximising KL(π(·|s) ‖ π(·|s+δ)); add κ·KL to loss; ε scheduled (5 PGD steps per minibatch, κ = 0.3, ε = 0.5, clean π(·|s) as a stop-gradient target)
- [x] (stretch, flag) `ramp_aug`: training on randomly sampled GPS ramps (`defences/ramp_aug.py`, installed in the training envs via `EnvSpec.obs_aug`; 50% of episodes, M4/M6 ranges)
- [x] Measure per-update overhead of each defence vs vanilla; set step budgets; write `configs/defences.yaml` (`scripts/benchmark_defences.py`, `docs/benchmark_defences.md`: pgd_at 1.9×, sa_reg 1.06×, others ≈ 1×; all keep 3M steps)
- [x] Smoke tests for each defence (`tests/test_defences.py`, 11 tests)

Acceptance
- [x] Each defence passes `--smoke` (PyBullet via `train.py`, MPE in pytest)
- [x] 5 seeds × each defence launched on Kaggle (or exact commands given) and fitting in CPU sessions (all 20 complete at 2,998,272 steps, fetched into `results/runs/defences_pybullet_n2_<defence>_s<seed>/`; none needed a resume. Kaggle allows 5 concurrent CPU sessions, so `--max-active 5` queued them in batches.)

**Result (preliminary, 5 seeds each, clean end-of-training eval on 10 episodes, no attack):**

| defence | eval return mean ± std (range) | pos error | crash | Kaggle train time | Kaggle sps |
|---|---|---|---|---|---|
| none (M3) | 324.4 ± 4.1 | 0.007–0.015 m | 0 | 1.6–1.9 h | 445–522 |
| noise | 308.0 ± 5.0 (301–313) | 0.027–0.042 m | 0 | 1.5–1.7 h | 493–560 |
| pgd_at | 303.1 ± 2.9 (298–306) | 0.035–0.044 m | 0 | 2.7–3.3 h | 255–303 |
| sa_reg | 251.0 ± 9.0 (240–265) | 0.078–0.142 m | 0 | 1.8–1.9 h | 432–457 |
| ramp_aug | 199.7 ± 67.2 (143–310) | 0.026–0.483 m | 0.20 on s3, else 0 | 1.3–1.9 h | 431–642 |

Every defence costs clean performance. noise and pgd_at lose 5–7% of return. sa_reg (κ 0.3, ε 0.5) loses about 23% and hovers 5–10× less precisely. ramp_aug costs the most and varies most across seeds: s4 is near vanilla (309.6), s1 drops to 143.4 with a 0.48 m position error, and s3 crashes in 2 of its 10 clean episodes. A likely cause, not yet verified, is that in half the training episodes its own GPS is offset by up to 4 m, so it learns to trust its position less. The settings are kept as recorded in the decisions log (no retuning before M6). M6 measures what this clean cost buys under attack.

## M6 — Evaluation sweep

Tasks
- [x] `configs/eval_sweep.yaml`: defences × 5 seeds × attacks {none, gaussian, fgsm, pgd ε-grid, gps_step, gps_ramp rate {0.05,0.2,0.5,1,2} × cap {10,30,60} × {constant, backloaded}, rigid_shift, byzantine} × targets {one, all}, 50 episodes each, unseen attack seeds (`configs/attacks_m6.yaml`, 109 configs, caps arena-scaled to 0.67/2/4 m, ε grid extended to 1.0; plus `configs/attacks_m6_long.yaml`, 41 slow-ramp configs in 30 s episodes, 20 episodes each)
- [x] CPU-time estimate first; split across Kaggle kernels (measured per-episode cost, ~4.5 core-h per model, ~110 core-h total; one Kaggle eval kernel per model, 25 kernels, queued 5 at a time)
- [x] `scripts/aggregate.py` → `results/summary.parquet`: mean ± std, median/IQR, success, crash rate, worst-case l_inf, worst-case physical, detection rate, mean time-to-detect (library in `src/swarm_robust/eval/aggregate.py`; also return when undetected, `aggregate.md` report)
- [x] Bootstrap 95% CIs on robustness gain over vanilla per attack family (H1) (seeds resampled within each defence; also the PGD-vs-ramp gain gap, H2 spill-over ratio and H3 Spearman CIs)
- [x] If scope was reduced, run on MPE too and label every result by env (not needed: the full PyBullet sweep fits on Kaggle, so no MPE runs)

Acceptance
- [x] Headline table printed (`results/aggregate.md`, `docs/eval_m6.md`)
- [x] Plain verdict on H1, H2, H3: supported / unsupported / inconclusive (H1 unsupported, H2 supported, H3 unsupported as stated; see below)

**Result (preliminary, 25 Kaggle eval kernels, all complete; 5 defences × 5 seeds × 150 configs, 156,750 episodes; `docs/eval_m6.md`):**
- **H1 unsupported.** The l_inf defences keep slightly *more* of their return against ramps than against PGD: the gain gap (PGD minus ramps) in retention is noise −0.07 [−0.10, −0.03] and pgd_at −0.06 [−0.10, −0.02]. Neither restores success under GPS attacks (0–8% under a 0.2 m step or a harm-seeking ramp). At ε ≤ 0.2, PGD barely hurts even vanilla (success ≥ 0.95).
- **H2 supported.** With one drone spoofed, the uncompromised drone's error is 13× its clean error for vanilla [11, 16], and swarm success is 7%. A single Byzantine liar takes vanilla success to 0.14 with 1% detected.
- **H3 unsupported as stated.** Damage and detection rate are positively rank-correlated for every defence (0.60–0.89, CIs above 0). In 30 s episodes, configs detected ≤ 20% of the time still cost 28–34% of clean return (2 cm/s ramp on all drones: 68% crashes, 5% detected).
- **Other findings:** l_inf attacks that hurt (ε ≥ 0.3) are 100% detected. sa_reg's high retention comes with clean success of only 0.37, i.e. insensitivity. ramp_aug did not improve ramp robustness (+0.05 [−0.12, 0.20]).

## M7 — Figures + GIFs

Tasks
- [x] Return/success vs PGD ε per defence (`fig1_pgd_eps`: retention + success, PGD-KL on all drones, RESEARCH.md ε ≤ 0.2 budget shaded)
- [x] Success vs ramp rate + rate × cap heatmap per defence (key mismatch figure) (`fig2_ramp_rate`: success and retention, 8 s and 30 s grids; `fig2b_ramp_heatmap` shows retention, because success is ~0 in almost every cell)
- [x] Grouped bars: worst-case l_inf vs worst-case physical per defence (`fig3_worst_case`: retention and success; l_inf split into ε ≤ 0.2 and all ε)
- [x] One-of-N vs all-N comparison (`fig4_one_vs_all`: success for 4 attacks plus the H2 spill-over ratio)
- [x] Impact vs detectability scatter (`fig5_detectability`: one point per defence × config, 8 s and 30 s panels, stealthy band ≤ 20% detected)
- [x] Training curves per defence (`fig6_training`: training-episode return/success from progress.csv. Clean eval was only logged at the end of training, so these returns include each defence's own training perturbation)
- [x] 3 side-by-side PyBullet GIFs (clean, PGD, stealthy ramp) on the best defence, spoofed vs true position drawn; each < 8 MB in `media/` (`clean.gif` 0.45 MB, `pgd.gif` 0.57 MB, `stealthy_ramp.gif` 0.73 MB; vanilla on the left, PGD-AT on the right; a red ghost marks the believed GPS fix. In the 30 s, 2 cm/s ramp, vanilla collides at 19.5 s and PGD-AT survives this episode, while the sweep says both crash in most episodes, so this is one episode, not a trend)

Acceptance
- [x] Figures in `figures/` as PDF + PNG, colour-blind-safe, consistent defence colours, CIs shown (`python scripts/make_figures.py`; bootstrap 95% CIs over the 5 seeds; vanilla is neutral grey, and the 4 hues pass the dataviz palette validator on all pairs, with markers/line styles as a second cue; tests in `tests/test_figures.py`)

## M8 — README + report

Tasks
- [x] README rewrite: TL;DR + headline, GIF, motivation, threat-model table with sources, method, results, limitations, reproduction commands, citations
- [x] `report/report.md` (4-6 page arXiv-style): abstract → future work. Done as LaTeX instead, `paper/main.tex` + `paper/refs.bib` (arXiv/venues need LaTeX). Bib entries verified against Crossref/arXiv (CurAd confirmed as IEEE Trans. Reliability). PDF built locally from main.tex with reportlab (no TeX install): `paper/paper.pdf`, 14 pages. Second literature pass added 5 refs (SwarmFuzz extended, AMI, MinMax, single-agent poisoning, Standen survey). Repo URL added: https://github.com/shhivamrane/robust-swarm-rl.
- [x] `CITATION.cff`, MIT `LICENSE`. Also `paper/project_summary.pdf` (2-page summary for faculty).
- [ ] 5 accurate SOP/resume bullets

Acceptance
- [ ] `pytest` passes; fresh clone runs the `--smoke` pipeline
- [ ] PLAN.md fully ticked, committed, tagged `v1.0`

## Decisions log

- 2026-11-16: `Research.md` renamed to `RESEARCH.md` so references work on case-sensitive filesystems (Kaggle/Linux).
- 2026-11-16: Dropped the calendar schedule; milestones are self-paced.
- 2026-11-16 (M1): **Python ≥ 3.12, not 3.10.** gym-pybullet-drones main requires ≥ 3.12 (since `d01d268`). It is pinned to `410c239`. PyBullet 3.2.7 has wheels only for Linux cp≤3.11, so it is compiled from source (MSVC locally, gcc on Kaggle, wheel cached as a Kaggle Dataset in M3). Kaggle's Python version must be checked in the M3 smoke test.
- 2026-11-16 (M1): **The PyBullet env uses the `VEL` action type.** Upstream `PID` takes an absolute waypoint, so a hover policy could ignore its observations and be trivially immune to spoofing. With `VEL`, the policy commands velocity from its GPS reading and the low-level controller uses the true state, which matches the "attacks act on the high-level observation" threat model in RESEARCH.md. Max speed is about 0.25 m/s (upstream `SPEED_LIMIT`).
- 2026-11-16 (M1): The observation adds each drone's hover target (needed for parameter sharing) and neighbours' **absolute** broadcast positions, and drops the upstream action buffer. Layout is in `docs/obs_layout.md`.
- 2026-11-16 (M1): Crash (out of bounds / tilt > 0.4 rad / pair distance < 0.1 m) sets `terminated`; timeout sets `truncated`. Start line spacing is 0.5 m and every target is at z = 1.0 m, so horizontal drift brings drones closer to each other.
- 2026-11-16 (M1): MPE fallback uses Farama `mpe2` (MPE left PettingZoo in 1.25). Its relative slices are computed from the true position, so GPS attacks on MPE must shift them explicitly.
- 2026-11-16 (M2): **Reward changed to `exp`: Σᵢ exp(−dᵢ/0.3 m).** Upstream's Σᵢ max(0, 2 − dᵢ⁴) is nearly flat within about 0.4 m, so a 200k-step PPO run settled about 0.54 m off target (0/10 successes). It would also hide attack damage, because a 0.3 m spoof-induced drift barely changes the return. The new reward stays positive, so crashing early still forfeits reward. Upstream's reward remains available via `--env-kwargs '{"reward_type": "upstream"}'`.
- 2026-11-16 (M2): **The action is a plain 3-D velocity command**, v = 0.25 m/s × a with ‖a‖ clipped to 1, converted internally to upstream's (unit direction, |speed|) VEL format. With upstream's 4-D format, PPO kept commanding "up" and drifted off target after reaching it.
- 2026-11-16 (M2): PPO design: parameter-shared actor and critic, team reward, per-agent advantages (optional centralised critic), timeout bootstrapping with γ·V(final obs), and a critic that always sees clean obs. A custom vector env replaces gymnasium.vector, which is too slow with our infos and hides the final obs. Normalised obs are clipped at ±10. This clip is part of the deployed policy, so M4 attacks pass through it.
- 2026-11-16 (M3): **Code reaches Kaggle embedded in the kernel script**: the launcher packs src/, scripts/, configs/ and pyproject.toml into a base64 tar.gz inside each generated `entry.py` (about 55 KiB). No GitHub clone or code Dataset to keep in sync, and each kernel records the git commit it ran. Resume works the same way: the fetched checkpoint is embedded.
- 2026-11-16 (M3): **Kernels make their own Python 3.13 venv with uv** instead of using Kaggle's image Python, whose version changes over time and may be < 3.12. The PyBullet wheel tag (cp313) therefore always matches. The wheels come from the `sr-build-wheel` kernel's output attached via `kernel_sources`; publishing a Dataset is optional.
- 2026-11-16 (M3): W&B on Kaggle uses the `WANDB_API_KEY` secret if attached, else offline mode plus `kaggle_fetch.py --wandb-sync`. The key is never embedded in kernel code.
- 2026-11-16 (M3): Kaggle's CPU image runs Python 3.13.18 on 4 × Xeon 2.2 GHz vCPUs with 33 GB RAM, which resolves the open Python-version item from M1. The uv venv is kept anyway, so the pipeline doesn't depend on the image.
- 2026-11-16 (M3): Run names are `<sweep>_<run>_s<seed>` (kernel slug `sr-<sweep>-<run>-s<seed>`), so smoke and baseline results never share a directory.
- Resolved (M4, see below): ramp caps of 10–60 m don't fit a 4 m arena over an 8 s episode. Rescale the caps or enlarge the arena and lengthen episodes, and record the choice.
- 2026-11-17 (M4): **Ramp scale: caps scaled to the arena, rates kept physical.** Outdoor caps 10/30/60 m × (4 m arena / 60 m box) = 0.67/2/4 m; rates stay 0.02–2 m/s (a rate is a speed relative to the drone's 0.25 m/s limit and the detector's filter). Naive step "a few m" → 0.2 m and 1 m. Episodes stay 8 s, so slow-ramp damage is a lower bound (`--env-kwargs '{"episode_len_sec": 20}'` to lengthen). Details in docs/attacks.md.
- 2026-11-17 (M4): **A spoofed drone broadcasts its spoofed fix** (`broadcast=True`): own-GPS attacks also shift the victim's slot in other drones' rows. All-drone spoofing with one shared offset is then exactly RigidShift.
- 2026-11-17 (M4): **Detector noise and threshold.** The sim is noise-free, so the detector adds its own seeded noise (σ_pos 0.05 m, σ_vel 0.02 m/s) and the threshold is the 99th percentile of the per-episode max statistic on clean rollouts (1% false alarms per episode, not per step). It checks own GPS only, so Byzantine lies are invisible to it by construction; a neighbour-consistency vote is an M6 extension.
- 2026-11-17 (M4): Byzantine bounds (0.5 m step; 0.2 m/s ramp to 1 m, "toward observer") are a design choice, since no source gives message-spoofing magnitudes.
- 2026-11-17 (M5): **l_inf defences train at ε = 0.5 (normalised), not 0.1–0.2.** In M4, PGD at ε ≤ 0.2 barely hurt vanilla (success ≥ 96%). A probe on 2 seeds × 5 episodes gave PGD-KL success 70% at ε = 0.3, 50% at 0.5 and 0% at 1.0. Training at ε = 0.5 makes the defences face a real threat. The M6 l_inf grid is extended to ε ∈ {0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0}, keeping RESEARCH.md's values. Noise augmentation uses σ = 0.5.
- 2026-11-17 (M5): pgd_at attacks each env's obs with p = 0.5 per step (mixing clean and adversarial rollouts to keep clean performance). The critic always sees clean obs. sa_reg uses the clean policy as a stop-gradient target. ramp_aug spoofs 50% of training episodes with ramps and RigidShift drawn from the evaluation ranges, so it is tested on its own training distribution. The critic and normaliser see the spoofed obs there, as the drone really would.
- 2026-11-17 (M5): Same 3M-step budget for every defence (fair comparison). The vanilla group is the M3 baseline runs, which use identical PPO settings.
- 2026-11-18 (M6): **Long-episode ramp supplement.** In 8 s episodes a 0.05 m/s ramp only reaches ~0.35 m, so caps never bind and the slow end of the rate range is barely tested. A second stage reruns slow ramps (0.02/0.05/0.2 m/s) and RigidShift in 30 s episodes, 20 episodes each, with the detector re-calibrated on 30 s clean episodes. The main 8 s grid is unchanged.
- 2026-11-18 (M6): **Statistics.** The seed (trained model) is the unit: episodes are averaged within a seed first. H1 gain = mean attacked return of the defence minus vanilla's, averaged over the family's configs (PGD-KL/value all ε; ramps + RigidShift), bootstrap over seeds within each defence. H3 = Spearman(damage, detection rate) across ramp configs.
- 2026-11-18 (M7): **Best defence for the GIFs = PGD-AT.** It has the highest worst-case l_inf return among the defences that keep clean success near 1.0. SA-reg retains more return, but succeeds on only 37% of clean flights (insensitivity rather than robustness, see docs/eval_m6.md). GIFs use model seed 0 on the first M6 eval env seed.
- 2026-11-18 (M7): Figure palette: vanilla is neutral grey #4a4a4a, noise #2a78d6, pgd_at #e34948, sa_reg #1baf7a, ramp_aug #eda100. These were chosen because 5 hues failed the all-pairs normal-vision/CVD check, while grey plus 4 hues passes.
