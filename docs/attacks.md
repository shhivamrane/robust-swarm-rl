# Attack library and detector (M4)

Code: `src/swarm_robust/attacks/` (one file per family), runner `src/swarm_robust/eval/attack_eval.py`, CLI `scripts/attack_eval.py`, grids `configs/attacks_m4.yaml` and `configs/attacks_smoke.yaml`, tests `tests/test_attacks.py`.

## Interface

Every attack has `reset(episode_seed, n_agents, layout)` and `__call__(obs, info, t, policy=None)`, a `targets` field (`"one"` = one victim, random per episode unless `victim` is set; `"all"` = every drone) and an `onset_step` (first active step, used for time-to-detect).

- **Physical attacks** (`gps_step`, `gps_ramp`, `rigid_shift`, `byzantine`) take and return the raw `(N, obs_dim)` observation in metres. Their signature matches the env's `obs_perturbation` hook, so they are installed on the env directly. They never touch the simulator, so reward and termination stay on the true state (tested).
- **Normalised attacks** (`gaussian`, `fgsm`, `pgd`) take and return the normalised `(N, obs_dim)` tensor the policy sees. They need `policy=PolicyHandle(agent, normalizer)`.

`make_attack(name, **params)` builds one. In a grid YAML, list-valued parameters expand into a grid, and `targets` defaults to both `one` and `all`.

| name | space | touches | key parameters |
|---|---|---|---|
| `none` | – | nothing | – |
| `gaussian` | normalised | whole row of each target | `sigma` |
| `fgsm` | normalised | whole row of each target | `eps`, `objective` ∈ {`kl`, `value`} |
| `pgd` | normalised | whole row of each target | `eps`, `objective`, `steps` = 10, `alpha_frac` = 0.25 |
| `gps_step` | physical | victim `own_pos` (+ its broadcast slot in other rows) | `magnitude_m` |
| `gps_ramp` | physical | same as `gps_step` | `rate` (m/s), `cap` (m), `profile` ∈ {`constant`, `backloaded`}, `direction` ∈ {`random`, `neighbour`} |
| `rigid_shift` | physical | every `own_pos` and every neighbour slot, same offset | `rate`, `cap`, `profile`; always `targets: all` |
| `byzantine` | physical | the liar's slot in OTHER drones' rows only | `mode` ∈ {`step`, `ramp`}, `magnitude_m`, `rate`, `cap`, `direction` ∈ {`toward_observer`, `random`} |

GPS and Byzantine attacks start at a random onset, uniform in [1, 3] s (`onset_min_s`, `onset_max_s`). l_inf attacks act from step 0.

## Design choices (state these in the report)

1. **A spoofed drone broadcasts its spoofed fix** (`broadcast=True`, the default). If drone v's GPS reads `p_v + b`, the other drones also receive `p_v + b`, because that is what v believes and transmits. With every drone spoofed by the same `b`, this gives exactly RigidShift. `broadcast=False` gives the "own row only" variant.
2. **Harm-seeking direction** (`direction: neighbour`). The policy steers its *believed* position onto the target, so the true drone moves by `−b`. Choosing `b` to point from the nearest neighbour to the victim drives the victim into that neighbour. The direction is fixed at onset from the true positions, i.e. the attacker knows the geometry.
3. **Back-loaded profile.** The slope rises linearly from 0 to `rate` over `ramp_up_s` = 4 s and then stays at `rate`. `|ḃ| ≤ rate` and `|b| ≤ cap` hold for both profiles (tested).
4. **l_inf objectives.** `kl` maximises KL(π(·|s) ‖ π(·|s+δ)) (MAD-style) from a random start inside the ball. `value` minimises the critic value V(s+δ) from δ = 0. PGD uses 10 steps of size ε/4.
5. **Byzantine bounds** are a design choice, since RESEARCH.md found no source for message-spoofing magnitudes: a 0.5 m step (the drones' start spacing) or a 0.2 m/s ramp capped at 1 m (a quarter of the arena width). The default direction makes the liar appear to approach each observer.

### Scale: arena-scaled caps, physical rates

RESEARCH.md's ramp numbers come from outdoor flights: rate 0.02–2 m/s, cap 10–60 m (Zongo et al. use a 60 m box). Our task is an 8 s hover in a 4 m arena (|x|, |y| ≤ 2 m) with a 0.25 m/s speed limit. Copying the 10–60 m caps would make them meaningless, since no offset can grow that large in 8 s at these rates, and anything over 2 m flies the drone out of the arena.

- **Caps are scaled by arena size, 4 m / 60 m = 1/15**: 10, 30 and 60 m become 0.67, 2 and 4 m. `configs/attacks_m4.yaml` uses 2 m; the M6 sweep uses all three.
- **Rates keep their physical m/s values (0.02–2 m/s).** A rate is a speed: it decides whether the drone can keep up and how quickly the detector's filter absorbs the bias. Rates above the drone's 0.25 m/s speed limit look like a step to the controller.
- **The "few m" naive step** becomes 0.2 m (3 m × 1/15) and 1 m.
- Episodes keep the 8 s training length, so the slowest ramps only reach `rate × (8 s − onset)`, e.g. 0.35 m at 0.05 m/s. Slow-ramp damage is therefore a lower bound. `--env-kwargs '{"episode_len_sec": 20}'` lengthens evaluation episodes. Hover is stationary, so a longer episode stays in-distribution for the policy.

### What ε means physically

The observation normaliser of the trained baselines has std ≈ 0.25 m (x), 0.02–0.03 m (y) and 0.30 m (z) on position, and 0.03 / 0.035 / 0.12 m/s on velocity. So **ε = 0.1 is about 2.5 cm in x, 2–3 mm in y and 3 cm in z, re-drawn every step**: much smaller than any GPS attack above. The target features are constant per drone (std ≈ 1e-4), so on those features an ε-ball is a large input change in network units but negligible in metres.

## Detector

`attacks/detector.py`: a per-drone innovation test on the GPS fix. Each drone runs a Kalman filter on position, predicting with its reported velocity (`x_pred = x_est + v·dt`). Its statistic is `νᵀS⁻¹ν` with ν = fix − prediction, which is χ²(3) on clean data. `window` W > 1 sums the last W statistics.

- **Noise model (design choice).** The simulator is noise-free, which would make any detector perfect. The detector therefore adds its own seeded noise to what the drone reports, σ_pos = 0.05 m and σ_vel = 0.02 m/s, and assumes those values in the filter. 0.05 m is arena-scaled GPS noise, between RTK (~2 cm) and consumer GPS (~1.5 m × 1/15 = 0.1 m). The policy never sees this noise.
- **Threshold.** The 99th percentile of the per-episode maximum statistic on clean rollouts, i.e. **1% false alarms per episode**: 30 calibration episodes × 20 noise draws per model, on seeds disjoint from evaluation. The `none` rows of each evaluation are an out-of-sample false-alarm check. A per-step 1% rate would alarm in nearly every 240-step episode.
- **Outputs per episode.** `detected` means an alarm at or after onset; `false_alarm` means one before onset; `time_to_detect` is seconds from onset to first alarm; `max_stat` is also recorded. An alarm on any drone counts.
- **Scope.** It checks each drone's *own* GPS, so it cannot see a Byzantine neighbour, whose lies only reach other drones' neighbour slots. Byzantine "detected" values are therefore near the false-alarm rate by construction. A neighbour range-consistency vote (SwarmRaft, μ+3σ) would be the matching detector; it is noted as an M6 extension.
- **Steady-state behaviour.** The filter gain is K ≈ σ_vel·dt / σ_pos ≈ 0.013, so a ramp with slope s m/s produces an innovation bias of about s·dt / K ≈ 2.5·s m. At 0.02 m/s that is ≈ 0.05 m (1σ) and hard to catch; at 0.2 m/s it is ≈ 10σ and caught within about a second.

## Seeds

Eval episodes use env seeds `2_000_000 + model_seed·10_000 + ep`, the same for every attack of a model (paired comparison). Calibration uses `3_000_000 + …`. Training env seeds are below 10⁶, and the end-of-training eval uses `1_000_000 + seed·1000 + ep`. Attack randomness is seeded from the episode seed, and detector noise from `[episode seed, 2]`.

## Running

```bash
python scripts/attack_eval.py --smoke                                  # < 1 min, untrained policy
python scripts/attack_eval.py --runs results/runs/baseline_pybullet_n2_none_s{0,1,2,3,4} \
    --attacks configs/attacks_m4.yaml --episodes 20 --name m4_vanilla  # ~1.5 h on the laptop, 6 workers
```

Outputs go to `results/attack_eval/<name>/`: `episodes.csv`, `summary.csv`, `summary.md`, `calibration.json` and `config.json`.

Column note: for `byzantine`, the "victims" are the *liars*. Their own position error stays small, and the damage shows up in `pos_error_others`, the drones that were lied to.
