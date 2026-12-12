# 2026-12-12 — Training fixes (ADR 0011) and S2/S3 retraining

## Why
The code check after the seed study (devlog 2026-12-11-seed-study, last section) found that the S2 > S3 result is
confounded: physics blow-ups had corrupted the observation normalizer in 8 of 10 runs (all S3 seeds), actions were
unbounded, and S3's learned $p$ put the foot targets under the floor. The user approved fixing items 1–3, checking
item 4 (learning rate) and rerunning S2/S3 with 5 seeds each ("그래 진행하고 어떻게 작업한건지 작성해놔.").

## How the work was done
1. **ADR first** (`docs/adr/0011-training-robustness-and-foot-floor.md`), then code, as the working rules ask.
2. **Thresholds from data, not guesses.** Before fixing the limits I measured the peaks in all 200 S4 rollouts of the
   seed study (`Reactor/outputs/s4_seeds/rep*/S*_seed*/*.npz`: logged wrench and qpos, 50 Hz, falls included).
   Velocities by finite differences of qpos (underestimate peaks inside a 20 ms step):

   | Quantity | median of per-rollout max | 99th pct | max | new limit |
   |---|---|---|---|---|
   | joint $|\dot q|$ [rad/s] | 17.4 | 27.1 | 27.8 | 100 (fail) |
   | root $|v|$ [m/s] | 1.5 | 2.6 | 2.8 | 20 (fail) |
   | root $|\omega|$ [rad/s] | 2.8 | 16.3 | 18.3 | 50 (fail) |
   | wrench torque, one axis [Nm] | 47 | 150 | 267 | 295 (action ±6) |

   The first draft of the ADR had a wrench clip of ±3 (145 Nm); the measurement showed 3 rollouts above 145 Nm, so the
   clip became ±6, a bound that changes nothing seen so far. Force peaks stayed below action 1.7.
3. **Foot floor check with a real p.** With S3 seed 4's `p_19950.npz` ($p_z$ = −2.36 cm), lower-foot target vs its
   standing height, old rule ($z_\text{nom}$ at $p = 0$, plus $p_z$) and new rule ($z_\text{nom}(p)$, $p_z$ projected
   to $\ge 0$):

   | Clip | $z_\text{nom}(0)$ | $z_\text{nom}(p)$ | old: lowest | old: frames < −0.5 cm | new: lowest |
   |---|---|---|---|---|---|
   | 07_01 | 5.79 cm | 6.09 cm | −2.66 cm | 17 % | 0.00 cm |
   | 02_01 | 3.96 | 3.29 | −1.69 | 17 % | 0.00 |
   | 05_02 | 4.55 | 4.84 | −2.66 | 68 % | 0.00 |
   | 05_06 | 3.10 | 3.30 | −2.56 | 44 % | 0.00 |
   | 60_01 | 2.86 | 2.97 | −2.47 | 20 % | 0.00 |

   (The code-check note said "4–44 %" with a different threshold; this table replaces it.)
4. **Checks:** `python -m Reactor.core.reference` (new test 5: random $p$ offsets, $z_\text{nom}(p)$ keeps the lowest
   foot exactly on its standing height; `project(..., z_min=0)`), `core.upper`, `core.reward`, the MuJoCo env smoke test
   (`python -m Reactor.sim.mujoco.tracking_env`: obs 391, runs), all pass.
5. **Isaac Lab smoke test:** 512 envs × 24 steps × 40 it, S3 (`--ttsa`), `--seed 1 --save-every 20`, run dir in the
   session scratchpad (not in the repo). Runs without errors at 37k steps/s; `/track/blowups` logged (0 in 40 it);
   `Upper/p_z_cm` stays 0 (the gradient pushes it down, the projection holds it); `Upper/z_nom_cm_mean` moves
   4.04 → 3.48 cm as $p$ moves; `p_latest.npz` written with `it = 39`, next to the final `model_39.pt`.
6. **Item 4, learning rate:** the smoke run's `Optimizer/learning_rate` is already 1e-5 after iteration 0 (one
   iteration = 5 epochs × 4 mini-batches; each mini-batch with KL > 2 × 0.009 divides the LR by 1.5, and
   $1\text{e-}3 / 1.5^{20} < 1\text{e-}5$). Same as in the seed study. Left unchanged (paper Tab. 2 values), noted in
   the ADR as a likely reason for slow late training.

## Changes
| File | Change |
|---|---|
| `sim/mujoco/tracking_env.py` | constants `ACT_CLIP = (10, 6)`, `OBS_CLIP = 100`, `RUNAWAY = (100 rad/s, 20 m/s, 50 rad/s)`; `runaway()`; actions clipped, obs `nan_to_num` + clip, runaway → failed, logs over non-blown-up envs + `/track/blowups`; `set_params` recomputes `z_nom(p)` (clip dict gets `h_feet`) |
| `sim/isaaclab/g1_tracking_env.py` | the same, on the GPU: clip in `_pre_physics_step`, `self.bad` in `_get_dones` (joint vel, root lin/ang vel, positions), obs clip in `_get_observations`, `set_params` recomputes `z_nom(p)` |
| `core/reference.py` | `vertical(..., p=None)`: $z_\text{nom}$ for the given offsets; `project(..., z_min=None)`; self-check test 5 |
| `sim/mujoco/g1.py` | `build_reference` passes `p` to `vertical` |
| `core/upper.py` | docstring: `z_nom` is held constant in the gradient (non-smooth min over frames) |
| `train.py` | TTSA projects with `z_min=0`; logs `Upper/z_nom_cm_mean`; `--save-every N` (default 50); `p_latest.npz` every iteration |

## Runs (started Sat 2026-12-12 20:50 local)
Same setup as the seed study (5 clips, `--init paper`, 4096 envs × 24 steps × 20000 it, S3 `--ttsa --eta 1e-4`),
`--save-every 250` (the disk is 95 % full: a run with 50 was 6.7 GB). Five in parallel, S2 and S3 interleaved so that
a stopped batch still leaves seeds of both:

| tmux | runs (one after another) |
|---|---|
| `fix_a` | S2 seed 1, then S3 seed 1 |
| `fix_b` | S3 seed 2, then S2 seed 2 |
| `fix_c` | S2 seed 3, then S3 seed 3 |
| `fix_d` | S3 seed 4, then S2 seed 4 |
| `fix_e` | S2 seed 5, then S3 seed 5 |

Launcher `Reactor/outputs/logs/fix/slot.sh`, logs `Reactor/outputs/logs/fix/<s2|s3>_seed<N>.log`, runs
`Reactor/outputs/s2_tracking/is_{s2,s3}_fix_seed<N>/`.
5 runs in parallel: 2.9 s/it (S2), 3.1 s/it (S3), GPU 97 %, 16.0 GB → ≈ 16–17 h per batch: first batch ≈ Sun 13:30,
second ≈ Mon 06:30 local (into the weekday, when the GPU is shared).

## Next
S4 as in the seed study (`model_19999` + `p_latest.npz` for S3, 3 rollouts per seed and clip), compare with the old
table, and count the normalizer dims with std > 10 in the new checkpoints (should be 0 everywhere).
