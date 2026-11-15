# M1 speed benchmark (local laptop)

`python scripts/benchmark_speed.py --envs pybullet mpe --repeats 5` on 2026-11-16. Machine: Intel Raptor Lake laptop (mixed P/E cores, 12 logical CPUs), Windows 11, Python 3.13, PyBullet 3.2.7 built from source. Raw output is in `results/benchmark.json` (gitignored).

Values are the median of 5 runs × 2000 steps, with random actions. "raw" means one env stepped directly with no gymnasium vector wrapper. An env step is one 30 Hz control step of the whole swarm, which is 8 PyBullet physics substeps.

| env | N | envs | env steps/s (median) | min–max | env steps / 12 h |
|---|---|---|---|---|---|
| pybullet | 2 | raw | 197 | 176–213 | 8.5 M |
| pybullet | 2 | 4 | 515 | 465–593 | 22.2 M |
| pybullet | 3 | raw | 147 | 137–148 | 6.4 M |
| pybullet | 3 | 4 | 431 | 421–449 | 18.6 M |
| pybullet | 4 | raw | 121 | 117–122 | 5.2 M |
| pybullet | 4 | 4 | 406 | 290–510 | 17.5 M |
| mpe | 2 | 1 | 5,656 | 5,196–5,872 | 244 M |
| mpe | 3 | raw | 3,515 | 3,245–3,714 | 152 M |
| mpe | 4 | 4 | 2,293 | 1,316–2,557 | 99 M |

Policy cost (CleanRL-sized 64×64 MLP, one thread): forward pass ≈ 0.1–0.3 ms and one PGD input-gradient step ≈ 0.1–0.6 ms per swarm step. That is small next to a PyBullet step (about 2–8 ms), so PGD-AT and SA-reg with a few PGD steps should cost tens of percent, not multiples. M5 measures this properly.

## Reading the numbers

- **The noise is real.** In a separate cProfile run, one raw 2-drone env reached about 600 steps/s, three times the median above. Windows moves the process between performance and efficiency cores. Treat these as rough order-of-magnitude figures. Kaggle's Xeon vCPUs will behave differently, so M3 re-measures there.
- **Where the time goes** (cProfile, N = 2): about 50% is upstream's DSLPID controller, which turns the `VEL` action into motor RPMs, about 15% is PyBullet physics, and the rest is state reads and our observation/info construction.
- **4 subprocess envs give about 2.6–3.5× one env.** Kaggle has about 4 vCPUs, so 4 envs is the realistic setting.

## Testbed decision (M1 gate)

The gate was "under about 2M env steps per 12 h session for 2 drones means switching the sweep to MPE". With the pessimistic single-env figure of about 8M, and allowing a 2× Kaggle slowdown plus about 50% PPO overhead, the estimate is still about 2–3M or more. With 4 envs it is about 5M or more. **Decision: PyBullet is the primary testbed**, at N = 2 first. N = 3–4 also looks affordable (about 17M per 12 h with 4 envs locally). MPE stays as the fallback and as a fast debugging env. **Re-check in M3** with the Kaggle smoke test. If Kaggle comes in under about 2M per session for 2 drones, revisit this decision.
