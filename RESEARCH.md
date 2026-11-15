# Stress-test drone swarms with realistic GPS spoofing

The most useful project you can finish in five weeks on free compute is a **threat-model mismatch study**. Train a 2-4 drone PPO swarm in gym-pybullet-drones. Harden it with the standard l_inf defences (SA-PPO-style smoothness regularisation and PGD adversarial training). Then show how those defences hold up against **physically realistic GPS-spoofing ramps**, meaning rate-limited, magnitude-capped and stealthy against an innovation detector, and against a Byzantine neighbour. The literature leaves this gap open. Robust-RL work on UAVs still mostly uses FGSM-style box perturbations, while GNSS-security papers use structured ramp attacks and no RL defences, and the research notes found **no RL paper that trains or evaluates against rate-limited GNSS ramp dynamics**. The single-agent defence lineage (SA-PPO, ATLA, PA-AD, WocaR-RL, PROTECTED) is mature on MuJoCo and Atari. Multi-agent defences (ERNIE, RMA3C) exist, but drone-swarm results are thin: the closest work is a 2026 sUAS separation paper using an FGSM adversary inside a 60 m box. Compute is the binding constraint. PyBullet is CPU-bound, and Kaggle CPU sessions give about 4 vCPUs and 12 hours, so keep the swarm small, measure throughput in week 1, and keep JaxMARL MPE as a fallback testbed. The report ends with eight ready-to-paste Claude Code prompts that build the project from an empty folder.

## Nine years of attacks have outrun l_inf defences

Observation attacks on deep RL started with **FGSM on Atari policies (Huang et al. 2017)**, which also found that perturbations transfer across policies ([arXiv 1702.02284](https://arxiv.org/abs/1702.02284)). Lin et al.'s strategically-timed attack reached similar damage while perturbing **only about 25% of steps** ([arXiv 1703.06748](https://arxiv.org/abs/1703.06748)). That matters for drones, because a spoofer also wants to act rarely and quietly. Learned adversaries then became the gold standard. ATLA trains an RL "optimal adversary" in an adversary-MDP ([arXiv 2101.08452](https://arxiv.org/abs/2101.08452)), and **PA-AD** makes this scale by having an RL director choose a policy-perturbation direction that a gradient actor then realises ([arXiv 2106.05087](https://arxiv.org/abs/2106.05087)). PA-AD is the attacker a serious defence paper is expected to beat. The 2025 frontier moves beyond small l_p balls toward semantically plausible, diffusion-guided perturbations ([arXiv 2511.07701](https://arxiv.org/html/2511.07701v1)). That shift supports the claim at the centre of this project: realistic threats do not look like ε-boxes.

Defences follow the same arc. **SA-MDP / SA-PPO** (NeurIPS 2020) formalised the state-adversarial MDP and added a regulariser bounding the policy's KL change inside an l_inf ball ([arXiv 2003.08938](https://arxiv.org/abs/2003.08938)). RADIAL-RL used bound propagation and introduced a greedy worst-case reward metric ([arXiv 2008.01976](https://arxiv.org/pdf/2008.01976)). **WocaR-RL** (NeurIPS 2022) optimises an estimate of worst-case reward directly, without training an attacker, and criticises attacker-training methods for "doubling the computational burden and sample complexity" ([NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8d6b1d775014eff18256abeb207202ad-Abstract.html)). **PROTECTED** (ICLR 2024 spotlight) pre-trains a set of non-dominated policies and switches among them at test time with EXP3, recovering natural reward that worst-case methods give up ([project page](https://protected-beyond-worst-case.github.io/home)). Purification methods denoise observations with diffusion models, including BP-DQN ([arXiv 2403.04050](https://arxiv.org/abs/2403.04050v1)) and DMBP ([code](https://github.com/zhyang2226/DMBP)). Certified methods such as CROP ([arXiv 2106.09292](https://arxiv.org/pdf/2106.09292)) give guarantees, but only at small radii and with many forward passes per step. Schott et al.'s 2024 survey maps the full landscape ([arXiv 2403.00420](https://arxiv.org/abs/2403.00420v2)). The research notes found no 2025-26 single-agent method that the community agrees has displaced WocaR or PROTECTED.

Multi-agent work shows that teams are fragile. Lin et al. 2020 attacked **a single agent's observations in SMAC** and cut the team win rate from **98.9% to 0%** ([arXiv 2003.03722](https://arxiv.org/abs/2003.03722)). Follow-up work picks which "critical agents" to attack ([arXiv 2306.06136](https://arxiv.org/html/2306.06136)). On the defence side, M3DDPG assumes worst-case teammates ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/4327)). The **State-Adversarial Markov Game** paper shows that robust Nash equilibria may not exist and proposes RMA3C, which maximises worst-case state value ([arXiv 2212.02705](https://arxiv.org/abs/2212.02705v5)). **ERNIE** makes policies Lipschitz through adversarial regularisation stabilised by a Stackelberg reformulation ([arXiv 2310.10810](https://arxiv.org/abs/2310.10810)). Communication attacks are a separate line: Xue et al. study message-level attacks ([arXiv 2108.03803](https://arxiv.org/abs/2108.03803v1)), and Sun et al. certify robustness when up to C of N messages are adversarial ([ICLR 2023](https://www.iclr.cc/virtual/2023/poster/11377)). The research notes found no canonical "robust MAPPO" and no head-to-head benchmark across ERNIE, RMA3C and M3DDPG, so evaluation in this subfield is not standardised. That works in your favour, because a clean, reproducible benchmark is itself a contribution.

The closest drone paper is **Zongo, Wei, Fotiadis and Topcu (arXiv 2603.28900, 2026)**. It models GPS spoofing for sUAS separation as R-contamination: with probability R an observation is replaced by an FGSM-style perturbation inside a box of **60 m position, 2 m/s velocity and 5° heading**, calibrated to urban multipath error. Their robust policy kept near-miss collisions near zero up to **R ≈ 0.35, versus 0.25 for the nominal policy** ([arXiv 2603.28900](https://arxiv.org/html/2603.28900v1)). It is still a sign-gradient box attack, though. The paper does not model the time dynamics of real spoofing, which is the opening this project uses.

## Real spoofers drift slowly, which l_inf boxes miss

GNSS interference is not hypothetical. About **123,000 aircraft were affected over the Baltic in January-April 2025**, with **27.4% of the region's flights affected in April**, according to a report submitted to ICAO ([Travel Tomorrow](https://traveltomorrow.com/russian-gps-interference-disrupts-nearly-123000-flights-in-four-months/)). The textbook demonstration remains UT Austin's 2013 spoofing of the yacht *White Rose of Drachs*. The fake signal gradually overpowered the real one, and course corrections "a few degrees" off put the ship on a parallel track hundreds of metres away while the crew's chart still showed a straight line ([UT News](https://news.utexas.edu/2013/07/30/spoofing-a-superyacht-at-sea/)). The lesson for threat modelling is that **competent spoofing means a seamless capture followed by a slow pull**, not a sudden jump.

Recent drone-security papers quantify this. A 2024 IEEE Access study shows that an attacker who shapes spoofed fixes around the **EKF estimate keeps PX4's innovation test ratio below threshold**, so the built-in check fails. Randomly scaling the Kalman gain restores detection ([IEEE Access 2024](https://doaj.org/article/3ba38236b8594ca9a212e55aebe56784)). The **RigidShift** attack adds a common, slowly growing offset to every drone in a swarm at **2-20 cm/s**. ArduPilot's glitch gate stayed silent, and an 8-drone SITL swarm accumulated about **10.1 m of drift**. Back-loaded nonlinear ramps delayed detection **about 5.7x** compared with constant-rate ramps ([arXiv 2608.06885](https://arxiv.org/pdf/2608.06885)). The same paper finds that relative-only swarm detectors score near chance (**AUC 0.48-0.56**) against a common shift. A detector using absolute anchors reaches AUC 1.0 at 5-20 cm/s but drops to 0.73 at 2 cm/s. A study of a Voronoi coverage swarm found that intermittent spoofing tripled convergence time and **increased distance travelled more than 5x** ([Inside GNSS](https://insidegnss.com/?p=193307)). SwarmRaft's threat model covers time-varying GNSS bias, forged UWB ranges and colluding Byzantine nodes, and it detects them with neighbour-residual voting at a μ+3σ threshold ([arXiv 2508.00622](https://arxiv.org/html/2508.00622v2)).

Other sensor channels are real but fit a high-level RL observation model less well. Acoustic resonance crashed a vulnerable drone in **all 20 trials** in Rocking Drones ([USENIX Security 2015](https://usenix.org/node/190941)). A later NDSS study found SITL control loops mostly resisted the attack outside 0-5 Hz ([NDSS 2023 slides](https://ndss-symposium.org/wp-content/uploads/2024/09/2023-f112-slides.pdf)). Optical flow can be steered by manipulating the ground texture ([WOOT 2016](https://www.usenix.org/conference/woot16/workshop-program/presentation/davidson)). IMU attacks act mainly through the low-level controller, so they are out of scope here.

These sources together give a threat taxonomy with concrete parameters:

| Attack | What it perturbs | Parameters (from sources) | Role in study |
|---|---|---|---|
| FGSM / PGD l_inf | whole observation vector | ε ∈ {0.05…0.2} on normalised obs | standard baseline, matches defence training |
| Naive GPS step | own position | sudden offset of a few m | "dumb attacker", easily detected |
| GPS ramp (stealthy) | own position only | rate 0.02-2 m/s, cap 10-60 m ([RigidShift](https://arxiv.org/pdf/2608.06885); [Zongo](https://arxiv.org/html/2603.28900v1)) | main contribution |
| Swarm-wide RigidShift | all drones, common offset | 2-20 cm/s | defeats relative-only checks |
| Byzantine neighbour | broadcast neighbour positions | 1 of N agents lies | MARL-specific channel |
| Learned ramp adversary (stretch) | own position, rate-limited policy | PPO adversary, action = ḃ | first RL adversary under ramp constraints |

One caveat: realistic *magnitudes* for swarm message spoofing were not found in any source, so the Byzantine-neighbour bounds are a design choice that the report should state openly.

## gym-pybullet-drones works, but measure its speed first

The environment is maintained at **learnsyslab/gym-pybullet-drones**. It supports Gymnasium and SB3 2.x and ships a 2-drone multi-agent hover task trained with `learn.py --multiagent true` ([GitHub](https://github.com/learnsyslab/gym-pybullet-drones)). The original paper is "Learning to Fly" (IROS 2021) ([arXiv 2103.02142](https://arxiv.org/pdf/2103.02142)). The main install trap is that **PyBullet has no prebuilt wheel above Python 3.10**, so pip compiles it from source. On Kaggle, either pin Python 3.10 or build the wheel once and upload it as a private Kaggle Dataset. The multi-agent env is a centralised, single-policy SB3 setup rather than a PettingZoo per-agent API, so you need a thin wrapper to perturb one drone's observation slice. No sourced steps-per-second figure exists. A 2026 paper calls PyBullet "both slower and less accurate than MuJoCo" and offers MuJoCo-Drones-Gym with PettingZoo and optional MJX extras ([arXiv 2606.08039](https://arxiv.org/pdf/2606.08039)). That paper is only months old, so treat it as a backup.

**JaxMARL MPE** is the compute-safe fallback. It reimplements the PettingZoo MPE scenarios with matching transitions, includes IPPO and MAPPO, and reports **about 14x faster single-run PPO** than PyMARL and up to 12,500x with vectorised training ([JaxMARL](https://arxiv.org/html/2311.10090v5)). "simple_spread" is a usable abstract stand-in for formation and coverage. Isaac Lab and OmniDrones need a strong NVIDIA stack and do not fit Kaggle.

For the training code, **CleanRL-style single-file PPO** (`ppo_continuous_action.py` is 331 lines) makes it far easier to inject attacks during rollouts and add regulariser terms than a modular library does ([CleanRL](https://arxiv.org/pdf/2111.08819)). Use SB3 only to sanity-check the baseline against the repo's examples. The official robust-RL repos target MuJoCo 1.5, gym v2 and a pinned auto_LiRPA commit ([ATLA repo](https://www.github.com/huanzhang12/ATLA_robust_RL); [PA-AD](https://arxiv.org/abs/2106.05087)). Read them as references and reimplement. The PGD variant of the SA-PPO regulariser (maximise the KL between clean and perturbed action distributions inside the ε-ball, then penalise it) adds only a small amount of code and needs no auto_LiRPA.

Kaggle's free tier provides **12-hour sessions** and roughly 30 GPU-hours a week. The GPU quota is not officially published ([gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)). CPU sessions reportedly have about 4 vCPUs and 32 GB RAM, `/kaggle/working` holds about 20 GB of persistent output, and internet access is available when enabled ([summary](https://huggingface-proxy.pages.dev/datasets/John6666/knowledge_base_md_for_rag_1/blob/93babea0b1c303124af8c062c459fbceea4c3208/kaggle_20251121.md)). The CLI workflow is `kaggle kernels init`, then editing `kernel-metadata.json` (`enable_internet: true`, `enable_gpu: false`, `dataset_sources`), then `push`, `status` and `output` ([metadata docs](https://github.xiaohuzi123231346.workers.dev/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)). PyBullet gains nothing from a GPU session, so **run CPU kernels with one seed each, in parallel**, and save checkpoints often. For scale, the 2026 IBAL robust-MARL paper trained for 10M steps on an RTX 3090 with a 32-core EPYC ([arXiv 2605.18024](https://arxiv.org/pdf/2605.18024)). That is about an order of magnitude beyond what you can afford, so the scoping below is a requirement.

The honest budget is a single unknown: env steps per second on 4 vCPUs. The per-step cost of the robust methods has to be measured too. A PGD inner loop multiplies the cost of each training update, which is why PGD-AT and SA-PPO are the affordable defences and ATLA-style adversary training is a stretch goal.

## Evaluate worst-case, per-attack, across five seeds

Robust-RL convention is to report **clean return, return under each attack, and the minimum across attacks at fixed ε**, sweep ε, and average over many episodes. ATLA used 50 evaluation episodes and **21 training runs per configuration**, released the median agent, and recommended at least 10 runs ([ATLA repo](https://www.github.com/huanzhang12/ATLA_robust_RL)). MARL papers report **mean ± std over 5 seeds** with unseen attack seeds. IBAL used FGSM ε = 0.1, Gaussian σ = 0.1 and single-agent action attacks ([arXiv 2605.18024](https://arxiv.org/pdf/2605.18024)). Five seeds is the realistic floor here. Report median and IQR as well, and call the results preliminary rather than definitive.

For a swarm, add task-level safety metrics. Use success rate (all drones within a tolerance of their targets at the end, no crash), **collision or near-miss count** (Zongo et al. use NMACs), mean position error to target, and time-to-failure under a ramp. The metric that makes this a security study rather than a pure RL one is **impact versus detectability**. Run a per-drone chi-square innovation test (GPS fix against a velocity-propagated prediction) and a neighbour range-consistency vote at μ+3σ ([SwarmRaft](https://arxiv.org/html/2508.00622v2)). Then report each attack's damage alongside its detection rate and time to detection. A stealthy ramp that does half the damage of PGD while staying undetected is the more alarming finding.

## The recommended scope: one swarm, four defences, six attacks

**Title (working):** "Does l_inf robustness protect drone swarms from realistic GPS spoofing? A threat-model mismatch study."

**Setup.** gym-pybullet-drones, 2 drones first (MultiHoverAviary-style hover or fixed formation), extended to 3-4 drones if throughput allows. Observations are kinematic state, not images. Train with CleanRL-derived PPO and a parameter-shared policy, so every drone runs the same network on its own observation slice. If week-1 benchmarking shows under about 2M steps per 12-hour session, run the full sweep on JaxMARL MPE simple_spread and use PyBullet only for a smaller confirmation run plus GIFs.

**Defences (4).** (1) Vanilla PPO. (2) Gaussian-noise augmentation. (3) PGD adversarial training at ε. (4) SA-PPO-style KL smoothness regulariser using PGD. For a stretch fifth, add "ramp-augmented training", which trains on randomly sampled ramps. It tests the obvious counter-hypothesis that realistic augmentation is all you need.

**Attacks (6).** The table above: FGSM, PGD, naive GPS step, stealthy GPS ramp (rate × cap grid), swarm-wide RigidShift, and a Byzantine neighbour. Each attack runs under both 1-of-N and all-N compromise. The stretch goal is a PPO adversary whose action is the ramp rate, constrained to |ḃ| ≤ v_max.

**Hypotheses.** H1: l_inf defences restore much of the clean performance under PGD, but much less under ramps of equal or smaller per-step magnitude, because ramps accumulate across time and hit correlated features. H2: compromising one drone degrades the whole swarm through its neighbour observations, which echoes Lin 2020. H3: the stealthy ramps that cause the most damage are also the hardest for the innovation detector to catch.

**Five-week plan (from 29 Nov 2026).** Week 1: environment, Kaggle pipeline, speed benchmark, baseline PPO. Week 2: attack library and baseline vulnerability curves. Week 3: defences trained, 5 seeds each, with parallel Kaggle kernels. Week 4: full evaluation sweep and detector. Week 5: figures, GIFs, README and a 4-6 page arXiv-style report. Do not cut the evaluation sweep to make room for a fancier defence. Admissions readers value a clean, honest benchmark more than a half-working new algorithm.

Your earlier IEEE SustainCom paper on RL for railway crowd control already shows applied RL. This project adds robustness and security, which is the "trustworthy AI" signal that MS committees in that area look for. Put both in the SOP as a single story about deploying RL safely.

## Conclusion

The field's blind spot is temporal structure. Every major defence, from SA-PPO to PROTECTED, certifies or trains against a per-step ε-ball, while every documented real spoofing attack, from the White Rose of Drachs to RigidShift, wins through slow accumulation below a detector's threshold. A student project that puts those two literatures side by side, using real parameters, a small swarm and a detectability axis, makes a contribution even if every hypothesis turns out wrong. If l_inf training does transfer to ramps, that result is publishable too.

The main risk is engineering, not research. PyBullet throughput on 4 vCPUs is unmeasured, and a wrong guess there can consume a week. The prompts below therefore treat benchmarking and a one-minute Kaggle smoke test as gates. They also keep the MPE fallback behind the same interface, so you can switch testbeds without rewriting the attacks or defences.

## Ready-to-paste Claude Code prompts

Run these in order in an empty folder, one prompt per Claude Code session or milestone. Each prompt assumes the previous milestone's acceptance checks passed. Commit after each one.

**Prompt 1: Kickoff (CLAUDE.md + PLAN.md + repo skeleton)**

```text
I'm a final-year B.Tech student with no prior code in this repo and no local GPU. I'm building a 5-week research project for US MS applications (RL / trustworthy AI), starting 29 Nov 2026:

"Does l_inf robustness protect drone swarms from realistic GPS spoofing?" — train a 2-4 drone PPO swarm in gym-pybullet-drones (learnsyslab/gym-pybullet-drones), harden it with l_inf defences (Gaussian noise aug, PGD adversarial training, SA-PPO-style KL smoothness regulariser via PGD), and evaluate against FGSM, PGD, naive GPS step, stealthy rate-limited GPS ramp (rate 0.02-2 m/s, cap 10-60 m), swarm-wide common-shift (RigidShift-style, 2-20 cm/s), and a Byzantine neighbour — each with 1-of-N and all-N compromise. Also measure detectability with a chi-square innovation detector. Fallback testbed: JaxMARL MPE simple_spread (or PettingZoo MPE) behind the same interface if PyBullet is too slow.

Constraints: compute is Kaggle free tier via the Kaggle CLI (CPU sessions ~4 vCPU, 12 h limit, one seed per kernel), logging via Weights & Biases, version control with git/GitHub. Python 3.10 (PyBullet has no wheels above 3.10). PPO must be CleanRL-style single-file PyTorch so attacks/regularisers are easy to inject. 5 seeds per config.

Please:
1. Create CLAUDE.md: project goal, the constraints above, coding conventions (type hints, small functions, config via dataclass + CLI args, every script runnable with --smoke for a <2 min run, seeds everywhere, no notebooks except Kaggle entrypoints), directory layout, "how to run locally / on Kaggle", and a rule that you must update PLAN.md checkboxes when finishing work.
2. Create PLAN.md with 8 milestones (M1 env setup + speed benchmark, M2 baseline PPO, M3 Kaggle pipeline + smoke test, M4 attacks, M5 defences, M6 evaluation sweep, M7 figures/GIFs, M8 README/report), each with tasks, acceptance criteria, and a week assignment.
3. Create skeleton: src/swarm_robust/{envs,algos,attacks,defences,eval,utils}/__init__.py, scripts/, kaggle/, configs/, tests/, results/ (gitignored), pyproject.toml, .gitignore, a minimal README stub.
4. git init and make the first commit.
Explain briefly what each file is for, since I'm new. Don't write training code yet.
```

**Prompt 2: M1 environment setup + speed benchmark**

```text
Read CLAUDE.md and PLAN.md. Do milestone M1.

1. Add install instructions and a scripts/setup_env.sh that installs gym-pybullet-drones from GitHub (learnsyslab) into Python 3.10, plus torch (CPU), wandb, gymnasium, numpy, matplotlib, imageio, pytest.
2. Write src/swarm_robust/envs/swarm_env.py: a wrapper around the multi-drone hover/aviary env (start with 2 drones, configurable N up to 4, kinematic observations only) that exposes per-agent observation slices and a clear mapping of which obs indices are "own GPS position", "own velocity", and "neighbour positions". This mapping is critical — attacks will perturb specific slices. Add an option to include neighbour relative positions in each agent's obs if the base env doesn't. Document the obs layout in a docstring and in docs/obs_layout.md.
3. Add a hook `obs_perturbation(obs, info, t) -> obs` that is identity by default (attacks plug in here later). Reward and termination must always use TRUE state.
4. Write scripts/benchmark_speed.py: measures env steps/sec for N in {2,3,4}, with 1 and 4 vectorised envs (SyncVectorEnv / subprocess), and policy forward pass cost. Print a table and save results/benchmark.json. Include an estimate: "env steps per 12 h Kaggle session".
5. Add a fallback envs/mpe_env.py with the same interface using PettingZoo MPE simple_spread (PyTorch path, no JAX required), so later code is env-agnostic.
6. Add tests/test_env.py (reset/step shapes, perturbation hook is applied, reward unaffected by perturbation).
Run what you can locally, update PLAN.md, commit.
```

**Prompt 3: M2 baseline PPO**

```text
Read CLAUDE.md and PLAN.md. Do milestone M2.

1. Write src/swarm_robust/algos/ppo.py: CleanRL-style continuous-action PPO in one file (based on cleanrl ppo_continuous_action.py), with parameter sharing across drones (each drone's obs slice goes through the same actor; centralised value optional via flag). Observation normalisation with saved running stats (attacks will operate in normalised space for l_inf and in physical metres for GPS attacks — keep both available).
2. Clear extension points: `perturb_fn` applied to observations during rollout (for adversarial training), and `extra_loss_fn(batch, policy)` added to the PPO loss (for SA-regulariser).
3. Checkpoint every K updates to a given dir (model + obs-normaliser + config + RNG state) and support --resume so a run survives Kaggle's 12 h limit.
4. W&B logging (project "swarm-robust"), with offline mode fallback if WANDB_API_KEY isn't set. Log: episodic return, success rate (all drones within tolerance of target, no crash), crash count, mean position error, SPS.
5. scripts/train.py with CLI: --env {pybullet,mpe} --n-drones --total-steps --seed --defence none --smoke.
6. Run a --smoke training locally and a short run (~200k steps) on 2 drones; report whether return increases. Suggest PPO hyperparameters suited to the throughput measured in M1.
Update PLAN.md, commit.
```

**Prompt 4: M3 Kaggle pipeline + smoke test**

```text
Read CLAUDE.md and PLAN.md. Do milestone M3: make everything runnable on Kaggle via the Kaggle CLI.

1. kaggle/build_wheel/: a kernel that builds a PyBullet + gym-pybullet-drones wheel for the Kaggle Python image and saves it to /kaggle/working, plus instructions to publish it as a private Kaggle Dataset (kaggle datasets create) so later kernels pip install it offline-fast.
2. kaggle/run_template/: kernel-metadata.json (kernel_type script, is_private true, enable_gpu false, enable_internet true, dataset_sources for the wheel dataset and a dataset with the repo code OR clone from GitHub), and an entry script that: installs deps, reads WANDB_API_KEY from Kaggle Secrets (kaggle_secrets.UserSecretsClient), runs scripts/train.py with args from a small JSON, writes checkpoints/results to /kaggle/working.
3. scripts/kaggle_launch.py: generates one kernel per (config, seed) from a sweep YAML, pushes them (kaggle kernels push), with unique slugs; scripts/kaggle_status.py and scripts/kaggle_fetch.py (kaggle kernels status / output) to poll and download results into results/<run_name>/.
4. Do a SMOKE TEST: write exact commands for me to run (I'll run kaggle CLI myself if you can't), a 2-minute --smoke job, and the expected output files. Add a troubleshooting section to README (auth via ~/.kaggle/kaggle.json, PyBullet build errors, internet toggle, 12 h limit + --resume).
5. Then a real baseline launch: 5 seeds × vanilla PPO, 2 drones, step budget chosen from M1 benchmark to fit in ~10 h.
Update PLAN.md, commit.
```

**Prompt 5: M4 attacks**

```text
Read CLAUDE.md, PLAN.md, docs/obs_layout.md. Do milestone M4: an attack library in src/swarm_robust/attacks/, all implementing a common interface: reset(episode_seed), __call__(obs_true, info, t, policy) -> obs_perturbed, with a `targets` argument ("one" = a chosen victim drone, "all").

Implement:
1. Gaussian random noise (σ in normalised space) — sanity baseline.
2. FGSM and PGD l_inf in normalised obs space (ε in {0.05,0.1,0.15,0.2}), maximising KL between clean and perturbed action distributions (MAD-style) and an alternative that minimises the critic value.
3. Naive GPS step: at a random onset time add a fixed offset (metres) to the victim's own-position slice only.
4. Stealthy GPS ramp: after onset, offset b(t) grows with |db/dt| <= rate (0.02-2 m/s) up to cap (10-60 m), direction fixed or chosen to maximise harm (e.g. toward nearest neighbour / away from target). Constant-rate and back-loaded (quadratic) profiles. Operates in physical units, then re-normalised.
5. Swarm-wide common shift (RigidShift-style): the same ramp applied to every drone's own GPS and consistently to the neighbour positions they receive.
6. Byzantine neighbour: one drone broadcasts false positions; only the neighbour-position slices in OTHER drones' obs are corrupted (bounded offset or ramp).
7. Detector: per-drone chi-square innovation test comparing reported GPS against a constant-velocity prediction from the previous estimate + (true-ish) velocity, with threshold calibrated on clean rollouts (false-alarm rate 1%). Log alarm times.
8. scripts/attack_eval.py: loads a checkpoint and runs N episodes per attack config, saving per-episode metrics (return, success, crashes, min inter-drone distance, position error, detected?, time-to-detect) to CSV.
9. Unit tests: ramp respects rate & cap; GPS attacks only touch intended slices; reward uses true state.
Run against the vanilla baseline and show me a quick table. Update PLAN.md, commit.
```

**Prompt 6: M5 defences**

```text
Read CLAUDE.md and PLAN.md. Do milestone M5: defences via the hooks in algos/ppo.py, selectable with --defence.

1. noise: Gaussian observation augmentation during rollouts (σ configurable).
2. pgd_at: PGD adversarial training — during rollouts, with probability p perturb observations with PGD l_inf at ε (from attacks/), schedule ε linearly from 0 to target over first 30% of training (as SA-PPO/ATLA do).
3. sa_reg: SA-PPO-style regulariser — for a batch, find the in-ε-ball perturbation maximising KL(π(·|s) || π(·|s+δ)) with a few PGD steps, add κ * KL to the loss (κ configurable, ε scheduled). No auto_LiRPA.
4. (stretch, behind a flag) ramp_aug: train with randomly sampled GPS ramps from attacks/ so we can test whether realistic augmentation alone suffices.
5. Report the per-update compute overhead of each defence vs vanilla (measure it), and adjust step budgets so every defence's 5-seed run fits in Kaggle CPU sessions; write the sweep YAML configs/defences.yaml.
6. Launch with scripts/kaggle_launch.py (or give me the exact commands). Add tests that each defence runs for --smoke.
Update PLAN.md, commit.
```

**Prompt 7: M6 evaluation sweep**

```text
Read CLAUDE.md and PLAN.md. Do milestone M6: the full evaluation sweep.

1. configs/eval_sweep.yaml: {vanilla, noise, pgd_at, sa_reg, (ramp_aug)} × 5 seeds × attacks {none, gaussian, fgsm, pgd ε∈{0.05,0.1,0.15,0.2}, gps_step, gps_ramp rate∈{0.05,0.2,0.5,1,2} m/s × cap∈{10,30,60} m × {constant, backloaded}, rigid_shift, byzantine} × targets {one, all}, 50 episodes each, unseen attack seeds. Estimate total CPU time first and split across Kaggle kernels.
2. scripts/aggregate.py: combine CSVs into results/summary.parquet; compute per (defence, attack): mean ± std across seeds and median/IQR, success rate, crash rate, worst-case across l_inf attacks and worst-case across physical attacks, detection rate and mean time-to-detect.
3. Statistical comparisons: for H1 (l_inf defence gains on PGD vs on ramps), compute "robustness gain over vanilla" per attack family with bootstrap 95% CIs across seeds.
4. If PyBullet throughput forced a reduced scope, run the same sweep on the MPE fallback and clearly label which results come from which env.
Print the headline table and tell me plainly whether H1, H2, H3 are supported, unsupported, or inconclusive. Update PLAN.md, commit.
```

**Prompt 8a: M7 figures + GIFs**

```text
Read CLAUDE.md and PLAN.md. Do milestone M7 using results/summary.parquet.

Make publication-quality matplotlib figures (consistent colour per defence, colour-blind-safe palette, error bars/CIs, saved as PDF + PNG to figures/):
1. Return/success vs PGD ε, one line per defence.
2. Success vs GPS ramp rate (and a heatmap rate × cap) per defence — the key "mismatch" figure.
3. Grouped bar: worst-case l_inf vs worst-case physical attack per defence.
4. One-of-N vs all-N compromise comparison.
5. Impact vs detectability scatter: x = detection rate, y = performance drop, one point per attack config, marker per defence.
6. Training curves (clean return) per defence from W&B or local logs.
Also render 3 side-by-side GIFs from PyBullet (clean, PGD, stealthy ramp) on the best defence, with the spoofed vs true position drawn if possible, saved to media/ (keep each < 8 MB for GitHub). Update PLAN.md, commit.
```

**Prompt 8b: M8 README + report**

```text
Read CLAUDE.md, PLAN.md, results/, figures/. Do milestone M8.

1. Rewrite README.md for an admissions reader and a researcher: one-paragraph TL;DR with the headline finding, GIF at top, motivation (real GPS spoofing is slow and stealthy; l_inf defences assume per-step boxes), threat model table with physical parameters and their sources, method, results figures, honest limitations (small swarm, few seeds, simulated detector, Kaggle compute), exact reproduction commands (local + Kaggle), and citations (SA-PPO arXiv 2003.08938, ATLA 2101.08452, PA-AD 2106.05087, WocaR-RL NeurIPS 2022, Lin et al. 2003.03722, Zongo et al. 2603.28900, RigidShift 2608.06885, gym-pybullet-drones 2103.02142, CleanRL 2111.08819).
2. Write report/report.md (convertible to a 4-6 page LaTeX/arXiv-style PDF): abstract, intro, related work, threat model, setup, results, discussion of H1-H3, limitations, future work (learned rate-constrained adversary, ERNIE/WocaR comparison, larger swarms, MuJoCo-Drones-Gym).
3. Add a CITATION.cff, a LICENSE (MIT), and make sure `pytest` passes and a fresh clone can run the --smoke pipeline.
4. Give me 5 bullet points I can reuse in my SOP and resume describing this project accurately — no overclaiming.
Update PLAN.md (all done), commit, and tag v1.0.
```
