# robust-swarm-rl

**Does ℓ∞ robustness protect drone swarms from realistic GPS spoofing? A threat-model mismatch study.**

Shivam Rane · paper: [`paper/paper.pdf`](paper/paper.pdf) (LaTeX source in [`paper/`](paper/)) · 2-page summary: [`paper/project_summary.pdf`](paper/project_summary.pdf)

<p align="center">
  <img src="media/stealthy_ramp.gif" width="32%" alt="Stealthy GPS ramp on a two-drone swarm">
  <img src="media/pgd.gif" width="32%" alt="PGD attack">
  <img src="media/clean.gif" width="32%" alt="Clean flight">
</p>

## TL;DR

Robust RL is usually tested against small per-step ℓ∞ perturbations (FGSM/PGD). Real GPS spoofers instead **drag the position fix slowly**, staying under the navigation filter's alarm. I trained a parameter-shared PPO two-drone swarm in PyBullet, hardened it with the standard ℓ∞ defences, and evaluated 25 models (5 policies × 5 seeds) over **150 attack configurations and 156,750 episodes**, measuring damage *and* detectability.

- At literature-sized budgets (ε ≤ 0.2), ℓ∞ attacks barely hurt even the undefended policy (success ≥ 0.95). A **0.2 m GPS step or a 0.2 m/s ramp on one drone drives success to 0–8% for every defence**.
- ℓ∞ defences recover a small, statistically clear share of return under spoofing, slightly *more* than under PGD. The expected "helps against PGD, not against ramps" gap (H1) does not appear, but no defence restores the mission.
- One spoofed drone raises the healthy drone's tracking error **13.2×** [95% CI 10.9–15.6] (H2, supported for N = 2).
- Damage and detection are positively correlated across ramps (Spearman 0.60–0.89, so H3 is not supported as stated). Even so, ramps flagged in ≤ 20% of 30 s episodes cost 28–34% of return, and a 2 cm/s ramp steering both drones together crashes 68% of undefended episodes while being flagged in 5%.

Results are **preliminary**: one task (hover), two drones, one simulator, five seeds per defence.

## Why this matters

Spoofing in the wild is a seamless capture followed by a slow pull. It is not a sudden jump: an innovation test or EKF glitch gate stays silent while the vehicle is walked off course. An ℓ∞ box around each observation is the wrong shape for that threat. It is too small to cover a growing bias, and it says nothing about stealth or about one drone's lie spreading through a swarm. This study measures how large that mismatch is.

## Threat model

GPS attacks act in physical metres on the observation only. Reward and termination always use the true state.

| Attack | What it perturbs | Parameters | Source |
|---|---|---|---|
| FGSM / PGD | whole normalised observation | ε ∈ {0.05 … 1.0} (ℓ∞) | Madry et al. 2018; Zhang et al. 2020 |
| GPS step (naive) | own position | 0.2 m, 1 m | scaled from "a few metres" |
| GPS ramp (stealthy) | own position | rate 0.02–2 m/s; caps 10/30/60 m scaled to the 4 m arena (0.67/2/4 m); constant or back-loaded | RigidShift (arXiv 2608.06885); Zongo et al. (arXiv 2603.28900) |
| RigidShift | all drones, common offset | 2–20 cm/s | Park & Yoo (arXiv 2608.06885) |
| Byzantine neighbour | the liar's slot in other drones' observations | 0.5 m step; 0.2 m/s ramp to 1 m | design choice (no published magnitudes) |

Each attack runs on one drone (1-of-N) and on all drones (all-N). A per-drone **χ² innovation detector**, calibrated to 1% false alarms on clean flights, reports a detection rate and time-to-detect for each attack. Design details are in [`docs/attacks.md`](docs/attacks.md).

## Method

- **Environment:** a two-drone hover task in [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) (pinned `410c239`) with a velocity action and an exp-distance reward. Each drone observes its own GPS position and velocity, its target, and its neighbours' broadcast positions ([`docs/obs_layout.md`](docs/obs_layout.md)).
- **Policy:** a CleanRL-style, parameter-shared PPO written from scratch in PyTorch ([`src/swarm_robust/algos/ppo.py`](src/swarm_robust/algos/ppo.py)), with hooks that inject attacks and defence losses. Every policy gets 3M environment steps.
- **Defences:**
  - none (vanilla);
  - Gaussian-noise augmentation (σ = 0.5);
  - PGD adversarial training (ε = 0.5);
  - an SA-PPO-style KL smoothness regulariser;
  - ramp augmentation, i.e. training on the spoofing distribution, as a reference.
- **Statistics:** the trained model is the unit of replication. Results are given as mean ± std over 5 seeds with bootstrap 95% CIs. Attack seeds are disjoint from training seeds and paired across defences.
- **Compute:** Kaggle's free CPU tier, one kernel per (model, seed). Launch, status and fetch are automated, and runs can resume across the 12 h limit.

## Results

| | |
|---|---|
| ![PGD vs epsilon](figures/fig1_pgd_eps.png) | ![Success vs ramp rate](figures/fig2_ramp_rate.png) |
| ![Worst case per family](figures/fig3_worst_case.png) | ![One vs all drones attacked](figures/fig4_one_vs_all.png) |
| ![Damage vs detectability](figures/fig5_detectability.png) | ![Training curves](figures/fig6_training.png) |

The full tables and per-hypothesis verdicts are in [`docs/eval_m6.md`](docs/eval_m6.md) and Section 4 of the [paper](paper/paper.pdf).

## Limitations

- One task, two drones, simulation only, and five seeds per defence.
- Ramp caps are scaled to a 4 m arena; rates stay physical.
- The detector checks each drone's own GPS only, with noise that we inject. Byzantine lies are invisible to it by construction.
- Defences were not re-tuned after training. SA-reg and ramp augmentation have low clean success, so part of SA-reg's "robustness" is insensitivity to its inputs.
- Not evaluated: certified defences, learned adversaries, or spoofing-aware methods such as CurAd and ARMOR.

## Reproduce

Requires Python ≥ 3.12. PyBullet is compiled from source; on Windows this needs the MSVC Build Tools.

```bash
bash scripts/setup_env.sh                          # venv at ~/.venvs/robust-swarm-rl
source ~/.venvs/robust-swarm-rl/Scripts/activate   # Linux/macOS: .../bin/activate
pytest

# every script has a --smoke mode that finishes in under 2 minutes
python scripts/train.py --env pybullet --n-drones 2 --seed 0 --defence none --smoke
python scripts/attack_eval.py --smoke
python scripts/aggregate.py --smoke
python scripts/make_figures.py --smoke

# full pipeline (training and evaluation run on Kaggle, see below)
python scripts/train.py --env pybullet --n-drones 2 --seed 0 --defence pgd_at --eps 0.5
python scripts/attack_eval.py --runs results/runs/<run> --attacks configs/attacks_m6.yaml --episodes 50 --name <name>
python scripts/aggregate.py          # results/runs/eval_*/ -> results/summary.parquet + aggregate.md
python scripts/make_figures.py       # figures/*.pdf + *.png
python scripts/make_gifs.py          # media/*.gif
```

Defences: `none`, `noise`, `pgd_at`, `sa_reg`, `ramp_aug`. The paper's numbers and figures all come from `aggregate.py` and `make_figures.py`.

### Running on Kaggle

Training runs on free Kaggle CPU kernels, one kernel per (config, seed). The launcher packs the current repo code into each kernel, so nothing has to be pushed to GitHub first.

```bash
pip install -e ".[kaggle]"          # the Kaggle CLI, in the project venv
kaggle auth login                   # one-time browser login
python scripts/kaggle_launch.py --build-wheel --username <you>   # once, ~30 min on Kaggle
python scripts/kaggle_status.py --watch 300                       # wait for sr-build-wheel: complete
python scripts/kaggle_launch.py configs/smoke.yaml                # ~10 min incl. install
python scripts/kaggle_launch.py configs/defences.yaml --max-active 5
python scripts/kaggle_launch.py configs/eval_sweep.yaml --max-active 5
python scripts/kaggle_fetch.py                                    # -> results/runs/<run>/
```

[`kaggle/README.md`](kaggle/README.md) explains the two kernel types.

<details>
<summary>Kaggle troubleshooting</summary>

- **Authentication.** `kaggle auth login` (browser) is easiest. Alternatives: an API token from kaggle.com/settings/api saved to `~/.kaggle/access_token`, or `KAGGLE_API_TOKEN` in the environment. A legacy `~/.kaggle/kaggle.json` also works. The launcher needs your username once (`--username`), then remembers it in `results/kaggle/manifest.json`.
- **"Internet is disabled" or pip can't download.** The kernels need internet (`enable_internet: true` is set). Kaggle only allows it after you verify a phone number on your account (Settings → Phone verification).
- **W&B.** Add `WANDB_API_KEY` under Add-ons → Secrets in the Kaggle editor. Without it, runs log offline, and you upload them afterwards with `python scripts/kaggle_fetch.py --wandb-sync`. Never put the key in code.
- **PyBullet build errors / slow setup.** If a kernel log says `no prebuilt PyBullet wheel attached`, it is compiling PyBullet itself (~20 min extra). Check that `sr-build-wheel` finished with status `complete`.
- **12 h limit and `--resume`.** Runs use `time_limit_h: 11` and exit cleanly with `"complete": false` in `status.json`. To continue, fetch them and then run `python scripts/kaggle_launch.py <sweep>.yaml --resume --seeds <s>`.
- **Too many kernels at once.** Kaggle allows 5 concurrent CPU sessions. With `--max-active 5`, the launcher queues the extra kernels, and runs that are already running or complete are skipped.

</details>

## Repository layout

```
src/swarm_robust/   envs/ (PyBullet + MPE wrappers), algos/ (PPO), attacks/, defences/, eval/, utils/
scripts/            train, attack_eval, aggregate, make_figures, make_gifs, kaggle_* launchers
configs/            training and attack sweeps (YAML)
kaggle/             kernel templates
tests/              pytest suite
docs/               observation layout, attack design, benchmarks, M6 results
paper/              main.tex, refs.bib, paper.pdf, project_summary.pdf
figures/, media/    paper figures (PDF + PNG) and GIFs
reports/, research_notes/   literature and novelty checks behind the paper
RESEARCH.md, PLAN.md        original research plan and milestone log
```

## Citation

```bibtex
@misc{rane2026linfspoofing,
  author = {Rane, Shivam},
  title  = {Does $\ell_\infty$ Robustness Protect Drone Swarms from Realistic {GPS} Spoofing? A Threat-Model Mismatch Study},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/shhivamrane/robust-swarm-rl}
}
```

Key references: SA-PPO (Zhang et al., NeurIPS 2020, arXiv 2003.08938), ATLA (arXiv 2101.08452), PA-AD (arXiv 2106.05087), WocaR-RL (NeurIPS 2022), PGD (Madry et al., ICLR 2018), RigidShift (arXiv 2608.06885), Zongo et al. (arXiv 2603.28900), CurAd (IEEE Trans. Reliability 2026), ARMOR (ICRA 2026), gym-pybullet-drones (arXiv 2103.02142), CleanRL (arXiv 2111.08819). The full verified list is in [`paper/refs.bib`](paper/refs.bib).

## License

MIT, see [LICENSE](LICENSE).
