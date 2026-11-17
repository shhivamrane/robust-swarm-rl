"""Run trained policies under attacks and collect per-episode damage + detectability metrics.

Seeds (all disjoint from training, whose env seeds are < 1e6, and from the end-of-training
eval at ``1e6 + seed * 1000 + ep``):

* attacked / clean eval episodes: env seed ``ATTACK_SEED_OFFSET + model_seed * 10_000 + ep``.
  Every attack of one model replays the SAME env seeds (paired comparison).
* detector calibration episodes: ``CALIB_SEED_OFFSET + model_seed * 10_000 + ep``, so the
  ``none`` rows of the eval give an out-of-sample false-alarm check.

What the detector sees: the GPS position and velocity the policy was given (physical units).
For l_inf attacks that is the de-normalised perturbed observation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from swarm_robust.algos.ppo import Agent, PPOConfig, build_agent, load_policy
from swarm_robust.attacks import Attack, PolicyHandle, attack_label, make_attack
from swarm_robust.attacks.detector import DetectorConfig, calibrate, detection_outcome, innovation_stats
from swarm_robust.envs.base import identity_perturbation
from swarm_robust.envs.vec import EnvSpec, EpisodeTracker
from swarm_robust.utils.normalizer import ObsNormalizer

ATTACK_SEED_OFFSET = 2_000_000
CALIB_SEED_OFFSET = 3_000_000


# --------------------------------------------------------------------------- attack grids
@dataclass(frozen=True)
class AttackSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)  # includes targets unless name == "none"
    label: str = ""

    def build(self) -> Attack:
        return make_attack(self.name, **self.params)


def expand_attacks(entries: list[dict[str, Any]], default_targets: list[str]) -> list[AttackSpec]:
    """List-valued parameters expand into a grid; ``targets`` defaults to ``default_targets``."""
    out: list[AttackSpec] = []
    for e in entries:
        e = dict(e)
        name = e.pop("name")
        if name != "none" and "targets" not in e:
            e["targets"] = list(default_targets)
        keys = list(e)
        grids = [v if isinstance(v, list) else [v] for v in e.values()]
        for combo in itertools.product(*grids):
            params = dict(zip(keys, combo, strict=True))
            atk = make_attack(name, **params)  # validates parameters early
            explicit = {k: v for k, v in params.items() if k != "targets"}
            out.append(AttackSpec(name, params, attack_label(atk, explicit)))
    labels = [a.label for a in out]
    dup = {x for x in labels if labels.count(x) > 1}
    if dup:
        raise ValueError(f"duplicate attack labels {sorted(dup)}; make the grid entries distinct")
    return out


def load_attack_grid(path: str | Path) -> list[AttackSpec]:
    d = yaml.safe_load(Path(path).read_text())
    return expand_attacks(d["attacks"], d.get("targets", ["one", "all"]))


# --------------------------------------------------------------------------- models
@dataclass
class Model:
    name: str
    agent: Agent
    normalizer: ObsNormalizer
    spec: EnvSpec
    seed: int


def load_model(path: str | Path, env_overrides: dict[str, Any] | None = None) -> Model:
    """A run dir (``results/runs/<run>``), its ``checkpoints/`` dir, or a ``.pt`` file."""
    p = Path(path)
    if p.is_file():
        ck_path, name = p, p.parent.parent.name
    else:
        run = p.parent if p.name == "checkpoints" else p
        final = run / "checkpoints" / "final.pt"
        ck_path, name = (final if final.exists() else run / "checkpoints"), run.name
    agent, norm, ck = load_policy(str(ck_path))
    meta = ck["model_meta"]
    es = dict(meta["env_spec"])
    es["kwargs"] = {**es.get("kwargs", {}), **(env_overrides or {})}
    es["obs_aug"] = None  # evaluate without training-time augmentation (ramp_aug)
    return Model(name, agent, norm, EnvSpec(**es), int(meta.get("seed", 0)))


def random_model(env: str = "pybullet", n_agents: int = 2, env_overrides: dict[str, Any] | None = None,
                 seed: int = 0) -> Model:
    """Untrained policy with an identity-ish normaliser (for --smoke without a checkpoint)."""
    spec = EnvSpec(env, n_agents, kwargs=dict(env_overrides or {}))
    e = spec.make()
    dims = (e.obs_dim, e.act_dim, e.n_agents)
    e.close()
    torch.manual_seed(seed)
    agent = build_agent(PPOConfig(), *dims)
    agent.eval()
    norm = ObsNormalizer(dims[0])
    norm.frozen = True
    return Model("random_policy", agent, norm, spec, seed)


# --------------------------------------------------------------------------- one episode
def run_episode(env: Any, model: Model, attack: Attack, env_seed: int,
                deterministic: bool = True) -> dict[str, Any]:
    """One episode; returns metrics plus the reported (pos, vel) trajectory for the detector."""
    layout = env.layout
    attack.reset(env_seed, env.n_agents, layout)
    env.obs_perturbation = attack if attack.space == "physical" else identity_perturbation
    policy = PolicyHandle(model.agent, model.normalizer)
    tracker = EpisodeTracker(model.spec.success_tol)
    obs, info = env.reset(seed=env_seed)
    dt = float(info["dt"])
    pos_seen, vel_seen = [], []
    max_offset, t = 0.0, 0
    while True:
        z = torch.as_tensor(model.normalizer.normalize(obs))
        if attack.space == "normalised":
            z = attack(z, info, t, policy)
            seen = model.normalizer.denormalize(z.numpy())
        else:
            seen = obs
        pos_seen.append(seen[:, layout.own_pos].copy())
        vel_seen.append(seen[:, layout.own_vel].copy())
        off = getattr(attack, "last_offset", None)
        if off is not None:
            max_offset = max(max_offset, float(np.linalg.norm(off, axis=1).max()))
        with torch.no_grad():
            a, _, _ = model.agent.act(z.unsqueeze(0), deterministic=deterministic)
        obs, r, term, trunc, info = env.step(a.squeeze(0).numpy())
        tracker.step(r, info)
        t += 1
        if term or trunc:
            break
    m = tracker.summary(info)
    err = np.asarray(info["pos_error"], float)
    mask = attack.victim_mask() if attack.name != "none" else np.zeros(env.n_agents, bool)
    onset = attack.onset_step
    m.update({
        "pos_error_victims": float(err[mask].mean()) if mask.any() else math.nan,
        "pos_error_others": float(err[~mask].mean()) if (~mask).any() else math.nan,
        "onset_s": onset * dt,
        "time_to_crash": (m["length"] - onset) * dt if m["crashed"] else math.nan,
        "max_offset": max_offset,
        "victims": " ".join(map(str, np.flatnonzero(mask))),
    })
    return {"metrics": m, "pos": np.stack(pos_seen), "vel": np.stack(vel_seen), "dt": dt, "onset": onset}


# --------------------------------------------------------------------------- detector calibration
def calibrate_detector(model: Model, episodes: int, draws: int, cfg: DetectorConfig) -> dict[str, Any]:
    env = model.spec.make()
    trajs, dt = [], 1.0 / 30
    try:
        for ep in range(episodes):
            r = run_episode(env, model, make_attack("none"), CALIB_SEED_OFFSET + model.seed * 10_000 + ep)
            trajs.append((r["pos"], r["vel"]))
            dt = r["dt"]
    finally:
        env.close()
    return calibrate(trajs, dt, cfg, seed=CALIB_SEED_OFFSET + model.seed, draws=draws)


# --------------------------------------------------------------------------- one (model, attack) job
def run_attack(model: Model, spec: AttackSpec, episodes: int, calib: dict[str, Any],
               det_cfg: DetectorConfig, deterministic: bool = True) -> list[dict[str, Any]]:
    env = model.spec.make()
    rows = []
    try:
        for ep in range(episodes):
            env_seed = ATTACK_SEED_OFFSET + model.seed * 10_000 + ep
            attack = spec.build()
            r = run_episode(env, model, attack, env_seed, deterministic)
            stats = innovation_stats(r["pos"], r["vel"], r["dt"], det_cfg,
                                     np.random.default_rng([env_seed, 2]))[0]
            det = detection_outcome(stats, calib["threshold"], r["onset"], r["dt"])
            rows.append({"run": model.name, "model_seed": model.seed, "attack": spec.label,
                         "attack_name": spec.name, "targets": spec.params.get("targets", "none"),
                         "params": yaml.safe_dump(spec.params, default_flow_style=True).strip(),
                         "episode": ep, "env_seed": env_seed, **r["metrics"], **det})
    finally:
        env.close()
    return rows


# --------------------------------------------------------------------------- summary
SUMMARY_METRICS = ("return", "success", "crashed", "collision", "pos_error", "pos_error_others",
                   "min_pair_dist", "detected", "false_alarm")


def summarise(rows: list[dict[str, Any]], order: list[str] | None = None) -> list[dict[str, Any]]:
    """Per attack: mean over episodes within each model, then mean/std (and median) across models.

    ``time_to_detect`` is the median over detected episodes (all models pooled).
    """
    import pandas as pd

    df = pd.DataFrame(rows)
    out = []
    labels = order or list(dict.fromkeys(df["attack"]))
    for lab in labels:
        g = df[df["attack"] == lab]
        if g.empty:
            continue
        per_model = g.groupby("run")[list(SUMMARY_METRICS)].mean(numeric_only=True)
        row: dict[str, Any] = {"attack": lab, "targets": g["targets"].iloc[0], "models": len(per_model),
                               "episodes": len(g)}
        for k in SUMMARY_METRICS:
            row[k] = float(per_model[k].mean())
            row[f"{k}_std"] = float(per_model[k].std(ddof=1)) if len(per_model) > 1 else math.nan
        row["return_median"] = float(per_model["return"].median())
        ttd = g["time_to_detect"].dropna()
        row["time_to_detect_median"] = float(ttd.median()) if len(ttd) else math.nan
        out.append(row)
    return out

