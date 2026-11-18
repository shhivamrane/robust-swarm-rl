"""M7 GIFs: PyBullet renders of vanilla vs the best defence, side by side, under three conditions.

Examples:
    python scripts/make_gifs.py --smoke    # random policy, one short low-res GIF -> results/smoke_gifs/
    python scripts/make_gifs.py            # media/{clean,pgd,stealthy_ramp}.gif

What is drawn: the real drones (PyBullet's CF2X model), a red ghost sphere at the position each
drone *believes* it is at (the GPS fix the policy was given: the spoofed fix for GPS attacks,
the de-normalised perturbed obs for PGD), and a small green sphere at each hover target. The
ghosts have no collision shape, so they don't change the physics. The episode seed is the first
M6 eval seed of model seed 0, so these are the same episodes the sweep scored.

Best defence: PGD-AT (decisions log, M7): highest worst-case l_inf return among the defences
that keep clean success (~1.0); SA-reg retains more but succeeds on only 37% of clean flights.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from swarm_robust.attacks import Attack, PolicyHandle, make_attack
from swarm_robust.envs.base import identity_perturbation
from swarm_robust.eval.attack_eval import ATTACK_SEED_OFFSET, Model, load_model, random_model

# (file stem, title, attack name, params, env overrides, step stride)
SCENES: list[tuple[str, str, str, dict[str, Any], dict[str, Any], int]] = [
    ("clean", "no attack (8 s, real time)", "none", {}, {}, 2),
    ("pgd", "PGD-KL ε 0.5, both drones (8 s, real time)", "pgd", {"eps": 0.5, "objective": "kl", "targets": "all"},
     {}, 2),
    ("stealthy_ramp", "GPS ramp 2 cm/s toward neighbour, both drones (30 s, 3× speed)", "gps_ramp",
     {"rate": 0.02, "cap": 2.0, "profile": "constant", "direction": "neighbour", "targets": "all"},
     {"episode_len_sec": 30.0}, 6),
]


@dataclass
class GifConfig:
    left: str = "results/runs/baseline_pybullet_n2_none_s0"
    right: str = "results/runs/defences_pybullet_n2_pgd_at_s0"
    out_dir: str = "media"
    width: int = 360
    height: int = 270
    fps: int = 15
    episode: int = 0
    max_mb: float = 8.0
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> GifConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f, v in GifConfig.__dataclass_fields__.items():
        if f == "smoke":
            p.add_argument("--smoke", action="store_true", help="random policy, 1 s clip, results/smoke_gifs/")
        else:
            p.add_argument(f"--{f.replace('_', '-')}", type=type(v.default), default=v.default)
    return GifConfig(**vars(p.parse_args(argv)))


# --------------------------------------------------------------------------- rendering
class Renderer:
    """Off-screen TinyRenderer camera plus ghost/target marker bodies on one aviary."""

    def __init__(self, env: Any, width: int, height: int) -> None:
        import pybullet as p

        self.p, self.env, self.cid = p, env, env.aviary.CLIENT
        self.w, self.h = width, height
        self.view = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=[0, 0, 0.9], distance=1.05,
                                                        yaw=0, pitch=-12, roll=0, upAxisIndex=2,
                                                        physicsClientId=self.cid)
        self.proj = p.computeProjectionMatrixFOV(fov=48, aspect=width / height, nearVal=0.05, farVal=10,
                                                 physicsClientId=self.cid)
        self.ghosts: list[int] = []

    def add_markers(self, targets: np.ndarray) -> None:
        """Call after env.reset (reset wipes the simulation)."""
        p = self.p
        ghost = p.createVisualShape(p.GEOM_SPHERE, radius=0.035, rgbaColor=[0.89, 0.29, 0.28, 1],
                                    physicsClientId=self.cid)
        tgt = p.createVisualShape(p.GEOM_SPHERE, radius=0.015, rgbaColor=[0.11, 0.69, 0.48, 1],
                                  physicsClientId=self.cid)
        self.ghosts = [p.createMultiBody(0, -1, ghost, basePosition=list(t), physicsClientId=self.cid)
                       for t in targets]
        for t in targets:
            p.createMultiBody(0, -1, tgt, basePosition=list(t), physicsClientId=self.cid)

    def frame(self, believed: np.ndarray) -> Image.Image:
        p = self.p
        for b, pos in zip(self.ghosts, believed, strict=True):
            p.resetBasePositionAndOrientation(b, list(map(float, pos)), [0, 0, 0, 1], physicsClientId=self.cid)
        _, _, rgb, _, _ = p.getCameraImage(self.w, self.h, self.view, self.proj, renderer=p.ER_TINY_RENDERER,
                                           physicsClientId=self.cid)
        return Image.fromarray(np.reshape(np.asarray(rgb, np.uint8), (self.h, self.w, 4))[:, :, :3])


def rollout_frames(model: Model, attack: Attack, env_seed: int, stride: int, width: int,
                   height: int) -> tuple[list[Image.Image], list[str], dict[str, Any]]:
    """One episode; a frame (plus status line) every ``stride`` control steps."""
    env = model.spec.make()
    try:
        layout = env.layout
        attack.reset(env_seed, env.n_agents, layout)
        env.obs_perturbation = attack if attack.space == "physical" else identity_perturbation
        policy = PolicyHandle(model.agent, model.normalizer)
        obs, info = env.reset(seed=env_seed)
        rend = Renderer(env, width, height)
        rend.add_markers(np.asarray(info["target_pos"]))
        frames, status, t, ret, crashed = [], [], 0, 0.0, False
        while True:
            z = torch.as_tensor(model.normalizer.normalize(obs))
            if attack.space == "normalised":
                z = attack(z, info, t, policy)
                seen = model.normalizer.denormalize(z.numpy())
            else:
                seen = obs
            believed = np.asarray(seen[:, layout.own_pos], float)
            if t % stride == 0:
                off = np.linalg.norm(believed - info["true_pos"], axis=1).max()
                err = float(np.mean(info["pos_error"]))
                frames.append(rend.frame(believed))
                status.append(f"t {t * info['dt']:4.1f} s   hover err {err:.2f} m   GPS off {off:.2f} m")
            with torch.no_grad():
                a, _, _ = model.agent.act(z.unsqueeze(0), deterministic=True)
            obs, r, term, trunc, info = env.step(a.squeeze(0).numpy())
            ret += r
            t += 1
            if term or trunc:
                crashed = bool(term)
                break
        frames.append(rend.frame(np.asarray(info["true_pos"])))
        status.append(f"t {t * info['dt']:4.1f} s   " + ("CRASHED" if crashed else "episode complete"))
        return frames, status, {"return": ret, "crashed": crashed, "steps": t}
    finally:
        env.close()


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def compose(left: tuple[list, list, str], right: tuple[list, list, str], title: str, hold: int) -> list[Image.Image]:
    """Side-by-side panels with a header; the shorter episode holds its last frame."""
    (lf, ls, ln), (rf, rs, rn) = left, right
    n = max(len(lf), len(rf)) + hold
    w, h = lf[0].size
    head, foot = 22, 18
    big, small = _font(13), _font(11)
    out = []
    for i in range(n):
        canvas = Image.new("RGB", (2 * w + 4, h + head + foot), (250, 250, 248))
        d = ImageDraw.Draw(canvas)
        d.text((6, 4), title, fill=(31, 31, 31), font=big)
        d.text((2 * w - 250, 6), "red = GPS fix the drone sees   green = target", fill=(90, 90, 90), font=small)
        for k, (fr, st, name) in enumerate(((lf, ls, ln), (rf, rs, rn))):
            j = min(i, len(fr) - 1)
            x0 = k * (w + 4)
            canvas.paste(fr[j], (x0, head))
            d.text((x0 + 6, head + 4), name, fill=(31, 31, 31), font=big)
            crash = st[j].endswith("CRASHED")
            d.text((x0 + 6, head + h + 2), st[j], fill=(200, 40, 40) if crash else (90, 90, 90), font=small)
        out.append(canvas)
    return out


def save_gif(frames: list[Image.Image], path: Path, fps: int) -> float:
    pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return path.stat().st_size / 1e6


def main(argv: list[str] | None = None) -> int:
    c = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    scenes = SCENES
    if c.smoke:
        scenes = [("smoke_ramp", "smoke: GPS ramp, random policy (1 s)", "gps_ramp",
                   {"rate": 0.5, "cap": 2.0, "targets": "all"}, {"episode_len_sec": 1.0}, 3)]
        c.out_dir, c.width, c.height = "results/smoke_gifs", 160, 120
    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for stem, title, name, params, env_kw, stride in scenes:
        panels = []
        for side, path, tag in (("left", c.left, "vanilla"), ("right", c.right, "PGD-AT")):
            if c.smoke:
                model, tag = random_model(env_overrides=env_kw, seed=int(side == "right")), f"random {side}"
            else:
                model = load_model(path, env_kw)
            seed = ATTACK_SEED_OFFSET + model.seed * 10_000 + c.episode
            frames, status, res = rollout_frames(model, make_attack(name, **params), seed, stride, c.width,
                                                 c.height)
            print(f"{stem:14s} {tag:8s} return {res['return']:.1f} steps {res['steps']} crashed {res['crashed']}")
            panels.append((frames, status, tag))
        mb = save_gif(compose(panels[0], panels[1], title, hold=c.fps), out / f"{stem}.gif", c.fps)
        print(f"wrote {out / f'{stem}.gif'} ({mb:.2f} MB)")
        ok &= mb < c.max_mb
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
