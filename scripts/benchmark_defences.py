"""Measure the per-update compute overhead of each defence against vanilla PPO.

Examples:
    python scripts/benchmark_defences.py --smoke              # < 2 min
    python scripts/benchmark_defences.py --updates 3          # full-size updates (4 envs x 512 steps)

Each defence trains for ``--updates`` PPO updates at the real batch size, with
``eps_warmup = 0`` so PGD runs at full cost from the first update (worst case). Reported:
seconds per update, training steps/s, and the ratio to vanilla. Writes
``results/benchmark_defences.json``; the step budget in ``configs/defences.yaml`` uses it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from swarm_robust.algos.ppo import PPOConfig, train
from swarm_robust.defences import DEFENCES, DefenceConfig, build_defence, seed_defence
from swarm_robust.envs.vec import EnvSpec
from swarm_robust.utils.config import add_dataclass_args, from_args
from swarm_robust.utils.seeding import set_seed


@dataclass
class BenchConfig:
    env: str = "pybullet"
    n_drones: int = 2
    defences: list[str] = field(default_factory=lambda: list(DEFENCES))
    updates: int = 3
    num_envs: int = 4
    num_steps: int = 512
    out: str = "results/benchmark_defences.json"
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> tuple[BenchConfig, DefenceConfig]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataclass_args(p, BenchConfig)
    add_dataclass_args(p, DefenceConfig)
    ns = p.parse_args(argv)
    bc, dc = from_args(BenchConfig, ns), from_args(DefenceConfig, ns)
    if bc.smoke:
        bc.updates, bc.num_envs, bc.num_steps = 1, 2, 64
        bc.out = "results/benchmark_defences_smoke.json"
    dc.eps_warmup = 0.0
    return bc, dc


class _LastMetrics:
    """Minimal logger: keeps the last ``charts/sps`` (timed after env start-up, unlike wall clock)."""

    def __init__(self) -> None:
        self.sps = float("nan")

    def log(self, metrics: dict, step: int) -> None:
        self.sps = float(metrics["charts/sps"])


def time_defence(name: str, bc: BenchConfig, dc: DefenceConfig) -> dict[str, float]:
    set_seed(0)
    defence = build_defence(name, dc)
    seed_defence(defence, 0)
    spec = EnvSpec(bc.env, bc.n_drones, obs_aug=defence.obs_aug)
    pc = PPOConfig(num_envs=bc.num_envs, num_steps=bc.num_steps, total_steps=bc.updates * bc.num_envs * bc.num_steps,
                   checkpoint_every=10**9)
    log = _LastMetrics()
    with tempfile.TemporaryDirectory() as tmp:
        train(pc, spec, 0, tmp, logger=log, perturb_fn=defence.perturb_fn, extra_loss_fn=defence.extra_loss_fn)
    return {"steps_per_s": log.sps, "s_per_update": pc.batch_steps / log.sps}


def main(argv: list[str] | None = None) -> dict:
    bc, dc = parse_args(argv)
    out: dict = {"config": asdict(bc), "defence_config": asdict(dc), "results": {}}
    for name in bc.defences:
        r = time_defence(name, bc, dc)
        out["results"][name] = r
        print(f"{name:10s} {r['s_per_update']:7.2f} s/update {r['steps_per_s']:7.0f} steps/s", flush=True)
    base = out["results"].get("none")
    if base:
        for name, r in out["results"].items():
            r["overhead_x"] = r["s_per_update"] / base["s_per_update"]
        print("overhead vs vanilla: " + ", ".join(f"{k} {v['overhead_x']:.2f}x" for k, v in out["results"].items()))
    Path(bc.out).parent.mkdir(parents=True, exist_ok=True)
    Path(bc.out).write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
