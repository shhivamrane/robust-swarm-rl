"""Train a parameter-shared PPO swarm policy.

Examples:
    python scripts/train.py --env pybullet --n-drones 2 --seed 0 --smoke
    python scripts/train.py --env pybullet --n-drones 2 --seed 0 --total-steps 200000
    python scripts/train.py --env pybullet --n-drones 2 --seed 0 --resume   # continue run

Outputs go to ``<run-root>/<run-name>/``: ``checkpoints/latest.pt`` (+ ``final.pt``),
``progress.csv``, ``eval.json``, ``config.json``, ``status.json`` (``complete`` is false if
``--time-limit-h`` stopped the run early; rerun with ``--resume``) and ``wandb/`` (if W&B is on).
Any PPO hyperparameter can be overridden from the CLI; see ``--help``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from swarm_robust.algos.ppo import PPOConfig, train
from swarm_robust.defences import DEFENCES, DefenceConfig, build_defence, seed_defence
from swarm_robust.envs.vec import EnvSpec
from swarm_robust.eval.rollout import evaluate
from swarm_robust.utils.checkpoint import LATEST, load_checkpoint
from swarm_robust.utils.config import add_dataclass_args, from_args
from swarm_robust.utils.run_logger import RunLogger
from swarm_robust.utils.seeding import set_seed


@dataclass
class TrainConfig:
    env: str = field(default="pybullet", metadata={"choices": ["pybullet", "mpe"]})
    n_drones: int = field(default=2, metadata={"help": "number of agents (drones) in the swarm"})
    env_kwargs: str = field(default="{}", metadata={"help": "JSON env config overrides, e.g. {\"reward_type\": \"upstream\"}"})
    seed: int = 0
    defence: str = field(default="none", metadata={"choices": DEFENCES})
    run_root: str = "results/runs"
    run_name: str | None = field(default=None, metadata={"help": "default: <env>_n<N>_<defence>_s<seed>"})
    resume: bool = field(default=False, metadata={"help": "continue from <run>/checkpoints/latest.pt"})
    eval_episodes: int = 10
    wandb: str = field(default="auto", metadata={"choices": ["auto", "online", "offline", "disabled"]})
    wandb_project: str = "swarm-robust"
    smoke: bool = field(default=False, metadata={"help": "tiny run (< 2 min) exercising the whole pipeline"})


def apply_smoke(tc: TrainConfig, pc: PPOConfig) -> None:
    tc.eval_episodes = 1
    pc.total_steps, pc.num_envs, pc.num_steps = 1024, 2, 64
    pc.update_epochs, pc.num_minibatches, pc.checkpoint_every = 2, 2, 4


def parse_args(argv: list[str] | None = None) -> tuple[TrainConfig, PPOConfig, DefenceConfig]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataclass_args(p, TrainConfig)
    add_dataclass_args(p, PPOConfig)
    add_dataclass_args(p, DefenceConfig)
    ns = p.parse_args(argv)
    tc, pc, dc = from_args(TrainConfig, ns), from_args(PPOConfig, ns), from_args(DefenceConfig, ns)
    if tc.smoke:
        apply_smoke(tc, pc)
        # Values the user set explicitly on the CLI win over the smoke defaults.
        for k, v in vars(ns).items():
            if v != p.get_default(k):
                for cfg in (tc, pc):
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
    return tc, pc, dc


def main(argv: list[str] | None = None) -> dict:
    tc, pc, dc = parse_args(argv)
    set_seed(tc.seed)
    name = tc.run_name or f"{tc.env}_n{tc.n_drones}_{tc.defence}_s{tc.seed}" + ("_smoke" if tc.smoke else "")
    run_dir = Path(tc.run_root) / name
    ckpt_dir = run_dir / "checkpoints"
    payload = None
    if tc.resume and (ckpt_dir / LATEST).exists():
        payload = load_checkpoint(ckpt_dir)
        print(f"resuming {name} from update {payload['update']} (step {payload['global_step']:,})")
    elif tc.resume:
        print(f"--resume given but no checkpoint in {ckpt_dir}; starting fresh")
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"train": asdict(tc), "ppo": asdict(pc), "defence": asdict(dc), "argv": sys.argv[1:] if argv is None else argv}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    defence = build_defence(tc.defence, dc)
    seed_defence(defence, tc.seed)
    spec = EnvSpec(tc.env, tc.n_drones, kwargs=json.loads(tc.env_kwargs), obs_aug=defence.obs_aug)
    logger = RunLogger(run_dir, config, mode=tc.wandb, project=tc.wandb_project, run_name=name,
                       resume_id=payload.get("wandb_id") if payload else None)
    print(f"run {name}: {pc.num_updates} updates x {pc.batch_steps} env steps, {pc.num_envs} envs, "
          f"wandb={logger.mode}")
    t0 = time.time()
    try:
        res = train(pc, spec, tc.seed, str(ckpt_dir), logger=logger, resume_payload=payload,
                    perturb_fn=defence.perturb_fn, extra_loss_fn=defence.extra_loss_fn,
                    extra_meta={"defence": tc.defence, "defence_config": asdict(dc)})
        ev = evaluate(res.agent, res.normalizer, spec.without_aug(), tc.eval_episodes, tc.seed)  # clean eval
        logger.log({f"eval/{k}": v for k, v in ev["mean"].items()}, step=res.global_step)
    finally:
        logger.close()
    (run_dir / "eval.json").write_text(json.dumps(ev, indent=2))
    status = {"complete": res.complete, "global_step": res.global_step, "total_steps": pc.total_steps,
              "wall_s_this_session": round(time.time() - t0, 1), "resumed": payload is not None}
    (run_dir / "status.json").write_text(json.dumps(status, indent=2))
    if not res.complete:
        print(f"INCOMPLETE: {res.global_step:,}/{pc.total_steps:,} steps; eval below is of the partial policy")
    eps = res.episodes
    if eps:
        k = max(1, len(eps) // 10)
        first = sum(e["return"] for e in eps[:k]) / k
        last = sum(e["return"] for e in eps[-k:]) / k
        print(f"training episodes: {len(eps)}; mean return first 10% {first:.1f} -> last 10% {last:.1f}")
    m = ev["mean"]
    print(f"eval ({tc.eval_episodes} ep, deterministic): return {m['return']:.1f}, success {m['success']:.2f}, "
          f"crash {m['crashed']:.2f}, pos error {m['pos_error']:.3f} m")
    print(f"outputs in {run_dir}")
    return ev


if __name__ == "__main__":
    main()
