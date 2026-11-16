"""CleanRL-style continuous-action PPO with parameter sharing across drones.

Based on CleanRL's ``ppo_continuous_action.py`` (Huang et al., arXiv 2111.08819), kept
in one file so attacks and regularisers are easy to inject. Differences from CleanRL:

* **Parameter sharing.** Observations are (envs, N agents, D). One actor (and one critic)
  processes every agent's row. Each PPO sample keeps all N agents of one env step
  together, so an optional centralised critic V(o_1..o_N) fits in the same batch.
* **Team reward.** Every agent gets the env's scalar team reward. Advantages are per agent
  (decentralised critic) or shared (centralised critic).
* **Truncation bootstrapping.** On a timeout the reward is augmented with gamma * V(final
  obs), and the step is then treated as terminal. Crashes are terminal without a bootstrap.
* **Clean critic.** With ``perturb_fn`` (adversarial training) the ACTOR sees the
  perturbed obs, and the CRITIC always sees the clean normalised obs, as in SA-PPO/ATLA.

Extension points (used by M5 defences):
* ``perturb_fn(obs_norm, ctx) -> obs_norm'``, applied to rollout observations before
  acting. ``ctx`` (:class:`PerturbContext`) gives the agent, normaliser, raw physical obs,
  layout and training progress, so it can do l_inf PGD in normalised space or physical
  GPS offsets via ``ctx.normalizer.normalize(raw + offset)``.
* ``extra_loss_fn(batch, agent) -> (loss, logs)``, added to the PPO loss on every
  minibatch. ``batch`` holds ``obs`` (what the actor saw), ``obs_clean``, ``actions``,
  ``logprobs``, ``advantages``, ``returns`` and ``progress`` (0 to 1, for eps schedules).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from swarm_robust.envs.base import ObsLayout
from swarm_robust.envs.vec import EnvSpec, make_vec_env
from swarm_robust.utils.checkpoint import load_checkpoint, save_checkpoint, set_rng_state
from swarm_robust.utils.normalizer import ObsNormalizer, RewardScaler


@dataclass
class PPOConfig:
    total_steps: int = field(default=1_000_000, metadata={"help": "swarm env steps summed over envs"})
    num_envs: int = field(default=4, metadata={"help": "parallel envs (subprocesses if > 1)"})
    num_steps: int = field(default=256, metadata={"help": "rollout length per env per update"})
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = field(default=None, metadata={"help": "early-stop epochs above this KL"})
    hidden: int = 64
    init_log_std: float = field(default=-0.5, metadata={"help": "initial log std of the Gaussian policy"})
    centralised_value: bool = field(default=False, metadata={"help": "critic sees all agents' obs"})
    obs_clip: float = field(default=10.0, metadata={"help": "clip normalised obs to +-this (part of the policy)"})
    norm_reward: bool = True
    checkpoint_every: int = field(default=10, metadata={"help": "save every K updates"})
    torch_threads: int = 1
    time_limit_h: float = field(default=0.0, metadata={
        "help": "stop cleanly (checkpoint + exit) after this many wall-clock hours; 0 = no limit"})

    @property
    def batch_steps(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_updates(self) -> int:
        return max(1, self.total_steps // self.batch_steps)


# --------------------------------------------------------------------------- networks
def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def mlp(inp: int, out: int, hidden: int, out_std: float) -> nn.Sequential:
    return nn.Sequential(
        layer_init(nn.Linear(inp, hidden)), nn.Tanh(),
        layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
        layer_init(nn.Linear(hidden, out), std=out_std),
    )


class Agent(nn.Module):
    """Shared Gaussian actor and critic. All inputs are normalised obs of shape (B, N, D)."""

    def __init__(self, obs_dim: int, act_dim: int, n_agents: int, hidden: int = 64,
                 centralised_value: bool = False, init_log_std: float = 0.0) -> None:
        super().__init__()
        self.obs_dim, self.act_dim, self.n_agents = obs_dim, act_dim, n_agents
        self.centralised_value = centralised_value
        self.actor_mean = mlp(obs_dim, act_dim, hidden, out_std=0.01)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        self.critic = mlp(obs_dim * n_agents if centralised_value else obs_dim, 1, hidden, out_std=1.0)

    def dist(self, obs: torch.Tensor) -> Normal:
        mean = self.actor_mean(obs)
        return Normal(mean, self.actor_logstd.expand_as(mean).exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, N, D) -> (B, N). A centralised critic gives every agent the same value."""
        if self.centralised_value:
            v = self.critic(obs.reshape(obs.shape[0], -1))
            return v.expand(-1, obs.shape[1])
        return self.critic(obs).squeeze(-1)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), d.entropy().sum(-1)


@dataclass
class PerturbContext:
    agent: Agent
    normalizer: ObsNormalizer
    raw_obs: np.ndarray  # (E, N, D) physical units, clean
    layout: ObsLayout
    global_step: int
    progress: float  # fraction of training done, 0 to 1
    rng: np.random.Generator


PerturbFn = Callable[[torch.Tensor, PerturbContext], torch.Tensor]
ExtraLossFn = Callable[[dict[str, Any], Agent], tuple[torch.Tensor, dict[str, float]]]


@dataclass
class TrainResult:
    agent: Agent
    normalizer: ObsNormalizer
    global_step: int
    episodes: list[dict[str, float]]
    complete: bool = True  # False if stopped early by time_limit_h (resume to finish)


def build_agent(cfg: PPOConfig, obs_dim: int, act_dim: int, n_agents: int) -> Agent:
    return Agent(obs_dim, act_dim, n_agents, cfg.hidden, cfg.centralised_value, cfg.init_log_std)


def load_policy(path: str) -> tuple[Agent, ObsNormalizer, dict[str, Any]]:
    """Load a trained agent + frozen normaliser from a checkpoint file or directory."""
    ck = load_checkpoint(path)
    m = ck["model_meta"]
    cfg = PPOConfig(**ck["ppo_config"])
    agent = build_agent(cfg, m["obs_dim"], m["act_dim"], m["n_agents"])
    agent.load_state_dict(ck["agent"])
    agent.eval()
    norm = ObsNormalizer(m["obs_dim"])
    norm.load_state_dict(ck["normalizer"])
    norm.frozen = True
    return agent, norm, ck


# --------------------------------------------------------------------------- training
def train(
    cfg: PPOConfig,
    spec: EnvSpec,
    seed: int,
    ckpt_dir: str,
    logger: Any = None,
    perturb_fn: PerturbFn | None = None,
    extra_loss_fn: ExtraLossFn | None = None,
    resume_payload: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> TrainResult:
    torch.set_num_threads(cfg.torch_threads)
    rng = np.random.default_rng(seed)
    venv = make_vec_env(spec, cfg.num_envs)
    E, N, D, A = venv.num_envs, venv.n_agents, venv.obs_dim, venv.act_dim
    T = cfg.num_steps

    agent = build_agent(cfg, D, A, N)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    normalizer = ObsNormalizer(D, clip=cfg.obs_clip)
    rscaler = RewardScaler(E, cfg.gamma)
    start_update, global_step = 0, 0
    if resume_payload is not None:
        agent.load_state_dict(resume_payload["agent"])
        optimizer.load_state_dict(resume_payload["optimizer"])
        normalizer.load_state_dict(resume_payload["normalizer"])
        rscaler.load_state_dict(resume_payload["reward_scaler"])
        start_update, global_step = resume_payload["update"], resume_payload["global_step"]
        set_rng_state(resume_payload["rng"])
        rng = np.random.default_rng([seed, start_update])  # fresh but deterministic stream

    meta = {"obs_dim": D, "act_dim": A, "n_agents": N, "env_spec": asdict(spec), "seed": seed, **(extra_meta or {})}

    def checkpoint(update: int, tag: str | None = None) -> None:
        save_checkpoint(ckpt_dir, {
            "agent": agent.state_dict(), "optimizer": optimizer.state_dict(),
            "normalizer": normalizer.state_dict(), "reward_scaler": rscaler.state_dict(),
            "update": update, "global_step": global_step, "ppo_config": asdict(cfg),
            "model_meta": meta, "wandb_id": getattr(logger, "run_id", None),
        }, tag=tag)

    buf_obs = torch.zeros(T, E, N, D)
    buf_obs_clean = torch.zeros(T, E, N, D)
    buf_act = torch.zeros(T, E, N, A)
    buf_logp = torch.zeros(T, E, N)
    buf_val = torch.zeros(T, E, N)
    buf_rew = torch.zeros(T, E, N)
    buf_done = torch.zeros(T, E)

    obs_raw = venv.reset(seed=seed * 1000 + start_update)
    all_episodes: list[dict[str, float]] = []
    t_start, steps_at_start = time.perf_counter(), global_step
    num_updates = cfg.num_updates
    complete = True

    try:
        for update in range(start_update, num_updates):
            progress = update / num_updates
            if cfg.anneal_lr:
                optimizer.param_groups[0]["lr"] = (1.0 - progress) * cfg.learning_rate
            episodes: list[dict[str, float]] = []

            # ---------------------------------------------------------------- rollout
            for t in range(T):
                normalizer.update(obs_raw.reshape(-1, D))
                obs_clean = torch.as_tensor(normalizer.normalize(obs_raw))
                obs_pol = obs_clean
                if perturb_fn is not None:
                    ctx = PerturbContext(agent, normalizer, obs_raw, venv.layout, global_step, progress, rng)
                    obs_pol = perturb_fn(obs_clean, ctx).detach()
                with torch.no_grad():
                    action, logp, _ = agent.act(obs_pol)
                    value = agent.value(obs_clean)
                next_raw, rew, term, trunc, final_raw, eps = venv.step(action.numpy())
                global_step += E
                episodes += eps

                done = term | trunc
                r = rscaler(rew, done) if cfg.norm_reward else rew
                r_t = torch.as_tensor(r).unsqueeze(1).expand(E, N).clone()
                boot = trunc & ~term
                if boot.any():
                    with torch.no_grad():
                        v_fin = agent.value(torch.as_tensor(normalizer.normalize(final_raw[boot])))
                    r_t[torch.as_tensor(boot)] += cfg.gamma * v_fin

                buf_obs[t], buf_obs_clean[t], buf_act[t] = obs_pol, obs_clean, action
                buf_logp[t], buf_val[t], buf_rew[t] = logp, value, r_t
                buf_done[t] = torch.as_tensor(done, dtype=torch.float32)
                obs_raw = next_raw

            # ---------------------------------------------------------------- GAE
            with torch.no_grad():
                next_value = agent.value(torch.as_tensor(normalizer.normalize(obs_raw)))
                adv = torch.zeros_like(buf_rew)
                last = torch.zeros(E, N)
                for t in reversed(range(T)):
                    nv = next_value if t == T - 1 else buf_val[t + 1]
                    nonterm = (1.0 - buf_done[t]).unsqueeze(1)
                    delta = buf_rew[t] + cfg.gamma * nv * nonterm - buf_val[t]
                    last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                    adv[t] = last
                ret = adv + buf_val

            # ---------------------------------------------------------------- update
            B = T * E
            b = {
                "obs": buf_obs.reshape(B, N, D), "obs_clean": buf_obs_clean.reshape(B, N, D),
                "actions": buf_act.reshape(B, N, A), "logprobs": buf_logp.reshape(B, N),
                "advantages": adv.reshape(B, N), "returns": ret.reshape(B, N), "values": buf_val.reshape(B, N),
            }
            mb_size = max(1, B // cfg.num_minibatches)
            clipfracs, extra_logs = [], {}
            for _epoch in range(cfg.update_epochs):
                perm = torch.randperm(B)
                for s in range(0, B, mb_size):
                    idx = perm[s:s + mb_size]
                    d = agent.dist(b["obs"][idx])
                    newlogp = d.log_prob(b["actions"][idx]).sum(-1)
                    entropy = d.entropy().sum(-1)
                    newv = agent.value(b["obs_clean"][idx])
                    logratio = newlogp - b["logprobs"][idx]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                    mb_adv = b["advantages"][idx]
                    if cfg.norm_adv:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(-mb_adv * ratio,
                                        -mb_adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                    mb_ret = b["returns"][idx]
                    if cfg.clip_vloss:
                        v_clip = b["values"][idx] + (newv - b["values"][idx]).clamp(-cfg.clip_coef, cfg.clip_coef)
                        v_loss = 0.5 * torch.max((newv - mb_ret) ** 2, (v_clip - mb_ret) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((newv - mb_ret) ** 2).mean()
                    loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss
                    if extra_loss_fn is not None:
                        mb = {k: v[idx] for k, v in b.items()}
                        mb["progress"] = progress
                        extra, extra_logs = extra_loss_fn(mb, agent)
                        loss = loss + extra
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                    break

            # ---------------------------------------------------------------- logging
            y_pred, y_true = b["values"].flatten().numpy(), b["returns"].flatten().numpy()
            var_y = np.var(y_true)
            sps = (global_step - steps_at_start) / (time.perf_counter() - t_start)
            metrics: dict[str, Any] = {
                "charts/sps": sps, "charts/lr": optimizer.param_groups[0]["lr"], "charts/update": update + 1,
                "losses/policy": pg_loss.item(), "losses/value": v_loss.item(), "losses/entropy": entropy.mean().item(),
                "losses/approx_kl": approx_kl.item(), "losses/clipfrac": float(np.mean(clipfracs)),
                "losses/explained_variance": float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y),
                "policy/std": agent.actor_logstd.exp().mean().item(),
                **{f"extra/{k}": v for k, v in extra_logs.items()},
            }
            if episodes:
                for key in ("return", "length", "success", "crashed", "pos_error", "min_pair_dist", "collision"):
                    metrics[f"episode/{key}"] = float(np.mean([e[key] for e in episodes]))
                metrics["episode/count"] = len(episodes)
            all_episodes += episodes
            if logger is not None:
                logger.log(metrics, step=global_step)
            if (update + 1) % cfg.checkpoint_every == 0:
                checkpoint(update + 1)
            if cfg.time_limit_h > 0 and update + 1 < num_updates                     and time.perf_counter() - t_start > cfg.time_limit_h * 3600:
                checkpoint(update + 1)
                complete = False
                print(f"time limit {cfg.time_limit_h} h reached at update {update + 1}/{num_updates}; "
                      "checkpoint saved, rerun with --resume to continue")
                break
        if complete:
            checkpoint(num_updates, tag="final")
    finally:
        venv.close()
    return TrainResult(agent, normalizer, global_step, all_episodes, complete)
