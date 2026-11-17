# M5 defence overhead

`python scripts/benchmark_defences.py --updates 4`: 2 drones, 4 envs × 512 steps per update (the real training batch), ε at its full value from the first update (worst case), on the laptop. Steps/s comes from the trainer's `charts/sps`, which excludes subprocess start-up. Raw file: `results/benchmark_defences.json`.

| defence | steps/s | s / update | vs vanilla | where the cost is |
|---|---|---|---|---|
| none | 212 | 9.7 | 1.00× | – |
| noise | 228 | 9.0 | 0.93× | one `randn` per step (within noise of vanilla) |
| pgd_at | 112 | 18.4 | **1.90×** | 10 PGD steps on the attacked envs at every rollout step |
| sa_reg | 201 | 10.2 | 1.06× | 5 PGD steps per minibatch (40 minibatches per update) |
| ramp_aug | 235 | 8.7 | 0.90× | GPS offset in the env worker (negligible) |

Laptop timings move by about ±10% from run to run (Windows P/E cores). Vanilla measured 285 steps/s in M2 and 212 here.

**Budget.** Vanilla ran at 445–522 steps/s on Kaggle (M3), i.e. 3M steps in 1.6–1.9 h. PGD's cost is fixed CPU work per step, and Kaggle runs the envs relatively faster, so pgd_at's ratio there may be somewhat above 1.9×. Even at 3× it needs about 5–6 h. **Every defence therefore keeps vanilla's 3M-step budget**, which keeps the comparison fair, with `time_limit_h: 11` and `--resume` as the safety net. The real Kaggle `charts/sps` of each defence run replaces this estimate.
