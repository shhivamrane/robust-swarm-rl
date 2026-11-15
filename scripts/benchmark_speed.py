"""Measure env throughput and policy cost to size every later experiment.

Prints a table and writes results/benchmark.json. Usage:

    python scripts/benchmark_speed.py            # full grid, a few minutes
    python scripts/benchmark_speed.py --smoke    # < 1 minute
    python scripts/benchmark_speed.py --envs pybullet mpe

"Env steps" are vector-env steps x number of envs, i.e. one control step of the whole
swarm. Agent-steps (what PPO batches over with parameter sharing) are env steps x N.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np

from swarm_robust.envs import make_env
from swarm_robust.utils.seeding import set_seed

KAGGLE_SESSION_SEC = 12 * 3600
KAGGLE_VCPUS = 4


@dataclass
class BenchConfig:
    envs: list[str] = field(default_factory=lambda: ["pybullet"])
    n_drones: list[int] = field(default_factory=lambda: [2, 3, 4])
    num_envs: list[int] = field(default_factory=lambda: [1, 4])
    steps: int = 2000  # vector steps per measurement
    repeats: int = 3  # measurements per cell; the table reports the median
    warmup: int = 50
    policy_batch_reps: int = 2000
    hidden: int = 64
    seed: int = 0
    out: str = "results/benchmark.json"
    smoke: bool = False

    def apply_smoke(self) -> None:
        if self.smoke:
            self.n_drones, self.num_envs = [2], [1, 2]
            self.steps, self.warmup, self.policy_batch_reps, self.repeats = 100, 5, 100, 1


def parse_args() -> BenchConfig:
    d = BenchConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", nargs="+", default=d.envs, choices=["pybullet", "mpe"])
    p.add_argument("--n-drones", nargs="+", type=int, default=d.n_drones)
    p.add_argument("--num-envs", nargs="+", type=int, default=d.num_envs)
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--repeats", type=int, default=d.repeats)
    p.add_argument("--warmup", type=int, default=d.warmup)
    p.add_argument("--policy-batch-reps", type=int, default=d.policy_batch_reps)
    p.add_argument("--hidden", type=int, default=d.hidden)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--out", default=d.out)
    p.add_argument("--smoke", action="store_true")
    cfg = BenchConfig(**{k.replace("-", "_"): v for k, v in vars(p.parse_args()).items()})
    cfg.apply_smoke()
    return cfg


def _env_factory(name: str, n: int):
    def thunk() -> gym.Env:
        return make_env(name, n_agents=n)
    return thunk


def bench_raw_env(name: str, n: int, steps: int, warmup: int, seed: int) -> dict:
    """Single env stepped directly, no vector wrapper: the per-process speed ceiling."""
    env = make_env(name, n_agents=n)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    acts = rng.uniform(-1, 1, size=(warmup + steps, n, env.act_dim)).astype(np.float32)

    def run(batch: np.ndarray) -> None:
        for a in batch:
            _, _, term, trunc, _ = env.step(a)
            if term or trunc:
                env.reset()

    run(acts[:warmup])
    t0 = time.perf_counter()
    run(acts[warmup:])
    sps = steps / (time.perf_counter() - t0)
    env.close()
    return {"env": name, "n_drones": n, "num_envs": 0, "env_steps_per_sec": sps,
            "agent_steps_per_sec": sps * n, "env_steps_per_12h": sps * KAGGLE_SESSION_SEC}


def bench_env(name: str, n: int, num_envs: int, steps: int, warmup: int, seed: int) -> dict:
    """Random-action throughput of ``num_envs`` copies (subprocesses when > 1)."""
    fns = [_env_factory(name, n) for _ in range(num_envs)]
    venv = gym.vector.AsyncVectorEnv(fns) if num_envs > 1 else gym.vector.SyncVectorEnv(fns)
    rng = np.random.default_rng(seed)
    venv.reset(seed=seed)
    shape = venv.action_space.shape
    for _ in range(warmup):
        venv.step(rng.uniform(-1, 1, size=shape).astype(np.float32))
    t0 = time.perf_counter()
    for _ in range(steps):
        venv.step(rng.uniform(-1, 1, size=shape).astype(np.float32))
    dt = time.perf_counter() - t0
    venv.close()
    sps = steps * num_envs / dt
    return {
        "env": name,
        "n_drones": n,
        "num_envs": num_envs,
        "env_steps_per_sec": sps,
        "agent_steps_per_sec": sps * n,
        "env_steps_per_12h": sps * KAGGLE_SESSION_SEC,
    }


def repeated(fn, repeats: int, *args) -> dict:
    """Run a benchmark ``repeats`` times; keep the median and the min/max spread.

    Laptops with mixed performance/efficiency cores give very noisy single numbers.
    """
    runs = [fn(*args) for _ in range(repeats)]
    sps = sorted(r["env_steps_per_sec"] for r in runs)
    med = float(np.median(sps))
    row = dict(runs[0])
    row.update(env_steps_per_sec=med, agent_steps_per_sec=med * row["n_drones"],
               env_steps_per_12h=med * KAGGLE_SESSION_SEC, sps_min=sps[0], sps_max=sps[-1], repeats=repeats)
    return row


def bench_policy(obs_dim: int, act_dim: int, batch: int, hidden: int, reps: int) -> dict:
    """CleanRL-sized actor-critic: forward cost, and forward+input-gradient (one PGD step)."""
    import torch
    from torch import nn

    torch.set_num_threads(1)

    def mlp(out: int) -> nn.Module:
        return nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))

    actor, critic = mlp(act_dim), mlp(1)
    x = torch.randn(batch, obs_dim)
    with torch.no_grad():
        for _ in range(10):
            actor(x), critic(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            actor(x), critic(x)
        fwd = (time.perf_counter() - t0) / reps
    xg = x.clone().requires_grad_(True)
    t0 = time.perf_counter()
    for _ in range(reps):
        loss = actor(xg).pow(2).sum()
        torch.autograd.grad(loss, xg)
    pgd_step = (time.perf_counter() - t0) / reps
    return {"batch": batch, "forward_us": fwd * 1e6, "pgd_step_us": pgd_step * 1e6}


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'env':<9}{'N':>3}{'envs':>6}{'env steps/s':>14}{'(min-max)':>16}{'agent steps/s':>16}"
           f"{'env steps / 12 h':>19}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        envs = "raw" if r["num_envs"] == 0 else str(r["num_envs"])
        spread = f"{r['sps_min']:,.0f}-{r['sps_max']:,.0f}"
        print(f"{r['env']:<9}{r['n_drones']:>3}{envs:>6}{r['env_steps_per_sec']:>14,.0f}{spread:>16}"
              f"{r['agent_steps_per_sec']:>16,.0f}{r['env_steps_per_12h']:>19,.0f}")


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    rows, policy = [], []
    for name in cfg.envs:
        for n in cfg.n_drones:
            probe = make_env(name, n_agents=n)
            obs_dim, act_dim = probe.obs_dim, probe.act_dim
            probe.close()
            print(f"benchmarking {name} N={n} raw single env ...", flush=True)
            rows.append(repeated(bench_raw_env, cfg.repeats, name, n, cfg.steps, cfg.warmup, cfg.seed))
            for k in cfg.num_envs:
                print(f"benchmarking {name} N={n} num_envs={k} ...", flush=True)
                rows.append(repeated(bench_env, cfg.repeats, name, n, k, cfg.steps, cfg.warmup, cfg.seed))
            policy.append({"env": name, "n_drones": n, **bench_policy(obs_dim, act_dim, n, cfg.hidden, cfg.policy_batch_reps)})
    print()
    print_table(rows)
    print()
    for p in policy:
        print(f"policy {p['env']} N={p['n_drones']}: forward {p['forward_us']:.0f} us, "
              f"one PGD step {p['pgd_step_us']:.0f} us (batch {p['batch']})")
    cpus = os.cpu_count()
    print(f"\nMeasured on {platform.processor() or platform.machine()} with {cpus} logical CPUs. "
          f"Kaggle CPU sessions have ~{KAGGLE_VCPUS} vCPUs: use the num_envs<={KAGGLE_VCPUS} rows, "
          "and treat them as an upper bound until re-measured on Kaggle (M3). "
          "Training adds PPO update time on top of env time.")
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": asdict(cfg),
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": cpus,
                    "python": platform.python_version()},
        "env": rows,
        "policy": policy,
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
