# M3 speed benchmark (Kaggle CPU kernel)

This benchmark ran inside the smoke kernel `sr-smoke-pybullet-n2-none-s0` on 2026-11-16, using `configs/smoke.yaml` → `benchmark_speed.py --n-drones 2 3 4 --num-envs 1 2 4 --steps 1000 --repeats 2`. Machine: Kaggle CPU session, "Intel Xeon CPU @ 2.20GHz", 4 vCPUs, 33 GB RAM, Linux, Python 3.13.18 (the image's own Python is also 3.13.18), PyBullet 3.2.7 from the `sr-build-wheel` kernel. The raw file is `results/runs/smoke_pybullet_n2_none_s0/kaggle/benchmark.json` (gitignored).

Values are the median of 2 runs × 1000 steps with random actions. One env step is one 30 Hz control step of the whole swarm. "raw" means one env stepped directly with no vector wrapper.

| N | envs | env steps/s | min–max | env steps / 12 h | laptop, same cell |
|---|---|---|---|---|---|
| 2 | raw | 414 | 411–418 | 17.9 M | 197 |
| 2 | 1 | 401 | 399–403 | 17.3 M | |
| 2 | 2 | 587 | 574–601 | 25.4 M | |
| 2 | 4 | 734 | 710–759 | 31.7 M | 515 |
| 3 | raw | 296 | 293–300 | 12.8 M | 147 |
| 3 | 4 | 554 | 550–557 | 23.9 M | 431 |
| 4 | raw | 226 | 224–227 | 9.7 M | 121 |
| 4 | 4 | 425 | 423–428 | 18.4 M | 406 |

Policy cost: forward pass ≈ 0.09 ms, one PGD input-gradient step ≈ 0.25 ms per swarm step, for N = 2–4.

## Reading the numbers

- **Kaggle is faster than the laptop and much less noisy** (min–max within ±3%). Single-env speed is about 2× the laptop's, because the laptop's numbers suffer from Windows moving processes between P and E cores.
- **4 envs on 4 vCPUs give about 1.8× one env.** They don't give 4× because the main process (the policy) shares the same 4 vCPUs. `num_envs: 4` stays the setting.
- **The M1 gate is passed with a wide margin:** about 32M raw env steps per 12 h session for 2 drones, against the ~2M threshold. PyBullet remains the testbed.

## Step budget for full runs

On the laptop, PPO training ran at about 55% of raw 4-env throughput: 285 of 515 steps/s, with the rest spent on the update, the normaliser and logging. Applying the same ratio to Kaggle gives about 400 training steps/s for N = 2. So **3M steps ≈ 2–2.5 h** per seed, well inside the ~10 h target. `time_limit_h: 11` plus `--resume` covers a slow session. The first baseline run's `charts/sps` replaces this estimate with a measured one.

**Measured (baseline runs):** `charts/sps` medians per seed were 522, 463, 445, 498 and 520 training steps/s (≈ 63–71% of raw 4-env throughput), so 3M steps took 1.6–1.9 h. Variation between seeds comes from the Kaggle machines, not the code.
