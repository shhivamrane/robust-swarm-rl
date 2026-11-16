# Observation layout

Every env returns `obs` with shape `(N, obs_dim)`. Row `i` is what agent `i` sees. Values are in **physical units** (metres, m/s, rad). Normalisation happens in the training code, not in the env. In code, the authoritative source is `env.layout` (an `ObsLayout`). Attacks should index through it and never hard-code column numbers.

The `obs_perturbation(obs, info, t)` hook edits these rows before the policy sees them. `info["true_obs"]` always holds the unperturbed rows. Reward and termination are computed from the simulator's true state.

## PyBullet drones (`envs/swarm_env.py`)

`obs_dim = 15 + 3·(N−1)` (N=2: 18, N=3: 21, N=4: 24).

| Columns | `ObsLayout` field | Content | Touched by |
|---|---|---|---|
| `0:3` | `own_pos` | own GPS position x, y, z (m) | GPS step, GPS ramp, RigidShift |
| `3:6` | `extra["own_rpy"]` | roll, pitch, yaw (rad) | l_inf attacks only |
| `6:9` | `own_vel` | velocity (m/s); the detector's velocity reference | l_inf attacks only |
| `9:12` | `extra["own_angvel"]` | angular velocity (rad/s) | l_inf attacks only |
| `12:15` | `extra["target_pos"]` | own hover target (m), mission data and not GPS-derived | l_inf attacks only |
| `15+3k : 18+3k` | `neighbour_pos[k]` | **absolute** broadcast position of the k-th other drone | Byzantine neighbour, RigidShift |

Neighbour order: row `i` lists the other drones in increasing id order, skipping `i`. Use `layout.neighbour_slot(observer, neighbour, N)` to find where drone `j` appears in drone `i`'s row.

How the GPS attacks map onto slices (implemented by `attacks.base.apply_gps_offsets`; see docs/attacks.md):
- **Own-GPS spoof of victim v**: add offset `b(t)` to `obs[v, own_pos]`. The policy's estimate of its distance to target and to neighbours (`target − own_pos` and `neighbour − own_pos`) both shift by `−b(t)`, as they would on a real drone. By default (`broadcast=True`) v also broadcasts its spoofed fix, so `obs[i, neighbour_slot(i, v)]` shifts by `+b(t)` for every `i ≠ v`.
- **RigidShift (swarm-wide common shift)**: add the same `b(t)` to every row's `own_pos` and every `neighbour_pos` slot. This is the all-drones own-GPS spoof with one shared offset. Relative geometry is unchanged and absolute position is wrong, which is why relative-only detectors miss it.
- **Byzantine neighbour j**: add offset to `obs[i, neighbour_slot(i, j)]` for every `i ≠ j`. Drone `j`'s own row is untouched.

Action (per drone): a 3-D velocity command `a ∈ [-1,1]³` meaning `v = 0.25 m/s × a` (‖a‖ clipped to 1). The low-level PID tracks it using the true state.

Episode: 30 Hz control (`dt = 1/30` s), 8 s by default, i.e. 240 steps. Arena: |x|, |y| ≤ 2 m, z ≤ 2 m. Leaving the arena, tilting past 0.4 rad, or two drones within 0.1 m is a crash (`terminated`). All of these are configurable in `SwarmEnvConfig`.

**Scale (resolved in M4):** RESEARCH.md's ramp parameters come from outdoor flights. M4 keeps rates in physical m/s and scales caps by the arena ratio 4 m / 60 m (10/30/60 m → 0.67/2/4 m). The reasoning is in docs/attacks.md.

## MPE `simple_spread` fallback (`envs/mpe_env.py`)

`obs_dim = 4 + 2N + 4(N−1)` (N=3: 18). 2-D world.

| Columns | Field | Content |
|---|---|---|
| `0:2` | `own_vel` | own velocity |
| `2:4` | `own_pos` | own absolute position |
| `4 : 4+2N` | `extra["landmark_rel"]` | landmark positions relative to own **true** position |
| `4+2N+2k : 6+2N+2k` | `neighbour_pos[k]` | k-th other agent, **relative** to own true position |
| rest | `extra["comm"]` | communication channels (always zero in simple_spread) |

`neighbour_pos_frame == "relative"`. The relative slices are computed by MPE from the true position. For a physically consistent own-GPS spoof on MPE, an attack must also subtract `b(t)` from `landmark_rel` and from every `neighbour_pos` slot of the victim's row. Attacks should branch on `layout.neighbour_pos_frame`.
