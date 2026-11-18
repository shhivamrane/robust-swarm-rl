# M6 evaluation sweep: results and verdicts (preliminary)

What this file is: the write-up of the full M6 sweep. It covers 5 defences × 5 seeds × 150 attack configs, 156,750 episodes in all, run on Kaggle (one kernel per trained model) with `configs/eval_sweep.yaml`. The raw numbers are in `results/summary.parquet` and the full report is `results/aggregate.md`, both from `python scripts/aggregate.py`. These results come from one task (2-drone hover), one simulator, and 5 seeds per defence, so they are preliminary.

**Setup.**
- **Main grid:** `configs/attacks_m6.yaml`, 109 configs × 50 episodes of 8 s.
- **Long grid:** `configs/attacks_m6_long.yaml`, 41 slow-ramp configs × 20 episodes of 30 s. The detector is recalibrated on clean 30 s episodes.
- **Seeds:** attack env seeds are disjoint from training seeds and paired across attacks and defences.
- **Unit of replication:** the trained model. Episodes are averaged within each seed first, then mean ± std is taken over the 5 seeds.
- **Retention** = attacked return ÷ the same model's clean return. It measures robustness separately from what a defence costs on clean flights.
- **Success** means the drones finish the episode within the position tolerance.

## Headline (main grid, mean ± std over 5 seeds)

Retention (fraction of clean return kept under attack); "det." is the detection rate on vanilla:

| attack | det. (vanilla) | none | noise | pgd_at | sa_reg | ramp_aug |
|---|---|---|---|---|---|---|
| clean | - | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| PGD ε0.2 | 49% | 0.90 ± 0.02 | 0.99 ± 0.01 | 0.97 ± 0.01 | 1.02 ± 0.01 | 0.90 ± 0.05 |
| PGD ε0.5 | 100% | 0.70 ± 0.03 | 0.82 ± 0.01 | 0.84 ± 0.03 | 1.06 ± 0.04 | 0.73 ± 0.11 |
| PGD ε1.0 | 100% | 0.38 ± 0.03 | 0.37 ± 0.02 | 0.46 ± 0.02 | 0.90 ± 0.07 | 0.38 ± 0.11 |
| GPS step 0.2 m (1 drone) | 88% | 0.82 ± 0.01 | 0.86 ± 0.02 | 0.87 ± 0.01 | 0.96 ± 0.01 | 0.85 ± 0.08 |
| ramp 0.2 m/s (1 drone) | 100% | 0.69 ± 0.06 | 0.81 ± 0.02 | 0.81 ± 0.03 | 0.98 ± 0.01 | 0.65 ± 0.26 |
| ramp 2 m/s, cap 4 m (all) | 100% | 0.26 ± 0.02 | 0.37 ± 0.03 | 0.36 ± 0.03 | 0.86 ± 0.01 | 0.43 ± 0.25 |
| RigidShift 2 cm/s | 3% | 0.89 ± 0.01 | 0.93 ± 0.01 | 0.92 ± 0.00 | 0.99 ± 0.01 | 0.96 ± 0.03 |
| Byzantine step (1 liar) | 1% | 0.90 ± 0.01 | 0.97 ± 0.02 | 0.95 ± 0.02 | 1.00 ± 0.01 | 0.97 ± 0.08 |

Success rate:

| attack | none | noise | pgd_at | sa_reg | ramp_aug |
|---|---|---|---|---|---|
| clean | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.99 ± 0.01 | 0.37 ± 0.34 | 0.20 ± 0.45 |
| PGD ε0.2 | 0.95 ± 0.05 | 0.99 ± 0.02 | 0.92 ± 0.09 | 0.17 ± 0.07 | 0.18 ± 0.41 |
| PGD ε0.5 | 0.56 ± 0.12 | 0.40 ± 0.15 | 0.28 ± 0.15 | 0.32 ± 0.09 | 0.03 ± 0.04 |
| PGD ε1.0 | 0.00 | 0.00 | 0.00 | 0.03 ± 0.03 | 0.00 |
| GPS step 0.2 m (1 drone) | 0.00 | 0.03 ± 0.02 | 0.06 ± 0.04 | 0.08 ± 0.10 | 0.03 ± 0.06 |
| ramp 0.2 m/s (1 drone) | 0.00 | 0.00 | 0.00 | 0.15 ± 0.21 | 0.00 |
| ramp 2 m/s, cap 4 m (all) | 0.00 | 0.00 | 0.00 | 0.01 ± 0.01 | 0.00 |
| RigidShift 2 cm/s | 0.45 ± 0.07 | 0.44 ± 0.08 | 0.34 ± 0.09 | 0.18 ± 0.20 | 0.08 ± 0.17 |
| Byzantine step (1 liar) | 0.14 ± 0.16 | 0.76 ± 0.17 | 0.45 ± 0.27 | 0.31 ± 0.26 | 0.00 |

Worst case per seed (lowest mean return over a family, main grid; clean returns: none 325, noise 307, pgd_at 306, sa_reg 251, ramp_aug 204):

| defence | l_inf, ε ≤ 0.2 | l_inf, all ε | physical | ramps |
|---|---|---|---|---|
| none | 293 ± 7 | 122 ± 8 | 82 ± 8 | 83 ± 9 |
| noise | 303 ± 4 | 113 ± 6 | 99 ± 7 | 114 ± 9 |
| pgd_at | 297 ± 5 | 141 ± 6 | 101 ± 7 | 111 ± 10 |
| sa_reg | 249 ± 9 | 222 ± 8 | 194 ± 8 | 206 ± 9 |
| ramp_aug | 181 ± 51 | 78 ± 31 | 62 ± 33 | 69 ± 42 |

## Verdicts

**H1, "l_inf defences help against PGD much more than against ramps": unsupported.**
- **The gap runs the other way.** The H1 statistic is the robustness gain over vanilla on PGD minus the gain on ramps, with a bootstrap 95% CI over seeds.
  - In retention it is negative for every l_inf defence: noise −0.066 [−0.096, −0.029], pgd_at −0.060 [−0.095, −0.021], sa_reg −0.21 [−0.24, −0.18].
  - In return it is also negative: noise −25 [−35, −12], pgd_at −23 [−35, −10].
  - So these defences keep somewhat more return against ramps than against PGD.
- **Retention gains are real but small, and they don't restore the mission.**
  - PGD at ε 0.5 (the training radius): pgd_at gains +14 pp of retention. At ε ≤ 0.2, gains are +3 to +4 pp.
  - Ramps: noise and pgd_at gain about +11 pp averaged over the family.
  - Success under a harm-seeking ramp or a 0.2 m GPS step stays at 0–8% for every defence.
  - Success under RigidShift 2 cm/s does not improve (vanilla 0.45, noise 0.44, pgd_at 0.34).
- **The mismatch the study expected does show up, in a different form.** At RESEARCH.md's budgets (ε ≤ 0.2), l_inf attacks barely hurt even vanilla: success ≥ 0.95. GPS attacks wreck every policy whether or not it is defended.
- **Success can understate l_inf defences.** They lose clean precision: hover error is 0.033–0.037 m against 0.011 m for vanilla. At ε 0.5, pgd_at keeps more return than vanilla (0.84 vs 0.70) but succeeds less often (0.28 vs 0.56).

**H2, "one compromised drone degrades the whole swarm": supported.**
- **Physical attacks on 1 of N drones** (main grid). The uncompromised drone's own position error rises to 13.2× its clean error for vanilla, 95% CI [10.9, 15.6]. Swarm success with one victim is 7%.
- **The l_inf defences reduce the spill-over but don't remove it.** The ratio is 3.7× for noise [2.6, 5.2] and 2.6× for pgd_at [2.3, 3.0]. Part of this is because their clean error is already about 3× higher.
- **One Byzantine liar** sending a 0.5 m step takes vanilla success to 0.14, with 1% detected. Noise (0.76) and pgd_at (0.45) are more robust to this.
- **sa_reg is the exception:** ratio 1.13, CI [0.96, 1.35], so inconclusive for it. That fits a policy that barely reacts to its inputs.
- **Scope:** only 2 drones were tested, so "the swarm" here means the other drone.

**H3, "the most damaging ramps are the least detectable": unsupported as stated.**
- **More damage goes with more detection.** Across ramp and RigidShift configs, the rank correlation between damage and detection rate is positive for every defence in both grids: 0.60–0.89, with every CI above 0.
- **Stealth is still not harmless when there is time for it to work.**
  - In the 30 s episodes, configs detected in ≤ 20% of episodes still cost 28–34% of clean return for none, noise and pgd_at, and up to 50%.
  - A 2 cm/s harm-seeking ramp on all drones crashes 68% of vanilla episodes and is detected in 5%.
  - RigidShift at 2 cm/s takes 30 s success to 0, with 11% detected, after a mean of about 18 s.
  - In the 8 s grid, the same stealthy configs cost only 3–5%.
- **What decides stealthy damage is exposure time, not the rank of damage against detection.**

## Other findings

- **l_inf attacks big enough to hurt are trivially detectable.** The innovation detector catches 100% of PGD episodes at ε ≥ 0.3, within 0.04–1.2 s, and 49% at ε 0.2. Below ε 0.15 PGD is ≤ 18% detected but also harmless (success ≥ 0.99). An l_inf perturbation is new noise at every step, which is exactly what an innovation test is designed to flag. A GPS ramp is smooth.
- **sa_reg "robustness" is mostly insensitivity.** It keeps ≥ 0.86 of its clean return under nearly everything and even gains slightly under l_inf noise (retention up to 1.07). But clean success is only 0.37 ± 0.34 and hover error is 0.10 m. A policy that ignores its inputs can't be steered, but it doesn't hover well either.
- **ramp_aug did not buy robustness to ramps.** Its retention gain on ramps is +0.05 [−0.12, 0.20], which is inconclusive. Clean success is 0.20 and seed-to-seed spread is large. Training on the evaluation attack distribution did not help at this budget (3M steps, 50% of episodes spoofed).
- **The policies stay stable over 30 s even though they were trained on 8 s episodes.** In the long grid's clean episodes, vanilla success is 1.00 and the false-alarm rate is 0%.
- **Compute:** 25 Kaggle kernels at 0.65–1.1 h each, about 26 kernel-hours in total.

## Caveats

- One task (hover), 2 drones, one simulator, and 5 seeds. Results are preliminary.
- Caps are scaled down to the arena (×1/15), while rates are physical (see `docs/attacks.md`). In 30 s at 0.02 m/s an offset only reaches about 0.56 m, so the 0.67/2/4 m caps never bind there, and those rows are identical across caps.
- The detector checks only the drone's own GPS, so Byzantine lies are invisible to it by construction. A neighbour-consistency check is future work.
- Defences were not retuned after M5 (settings are in the PLAN.md decisions log). sa_reg at κ 0.3 and ramp_aug at this budget might do better with tuning. These results cover the configurations tested, not each defence family at its best.
