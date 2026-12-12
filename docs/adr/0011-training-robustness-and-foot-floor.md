# ADR 0011 · Keep physics blow-ups out of training, bound the actions, keep foot targets on the floor

**Status:** accepted (2026-12-12, user: "그래 진행하고 어떻게 작업한건지 작성해놔."), implemented in
`Reactor/sim/isaaclab/g1_tracking_env.py`, `Reactor/sim/mujoco/tracking_env.py` (constants shared by both backends),
`Reactor/core/reference.py`, `Reactor/sim/mujoco/g1.py`, `Reactor/train.py`. Applies to new runs only; the seed-study
runs (`is_{s2,s3}_paper_seedN`) stay as they were trained.

## Context
The 5-seed study (devlog 2026-12-11-seed-study) found S2 > S3 beyond the seed spread, but the code check after it
showed that the comparison is confounded:

1. **Physics blow-ups corrupt the observation normalizer for good.** One of 4096 MJWarp envs occasionally diverges.
   `_get_dones` only fails an env when a body *position* is non-finite, so steps with huge but finite velocities reach
   the observations. rsl_rl's `EmpiricalNormalization` keeps a cumulative mean/var, so one such step inflates the std
   of the affected inputs to 10 … 2·10⁵ (normal 0.3 … 3) for the rest of the run: the policy loses those inputs.
   Corrupted dims at the end: S2 seeds 1–5 = 1, 0, 24, 0, 11; S3 = 8, 35, 146, 27, 10. Correlation with final body
   error over the 10 runs: 0.86. The two clean runs are the two best runs.
2. **Actions are unbounded.** `RslRlVecEnvWrapper(env)` has no clip, so the root wrench is unbounded (action 1 =
   163 N / 50 Nm) and raw actions re-enter the observation as $a_{t-1}, a_{t-2}$, spreading item 1.
3. **S3's p pushes the foot targets under the floor.** $z_\text{nom}$ is computed once at $p = 0$ (lowest foot on the
   floor), but $g(p)$ adds the learned offsets on top. All S3 seeds learn $p_z = -2.0 \dots -3.2$ cm. With seed 4's
   $p$ the lower-foot target goes down to 1.7–2.7 cm below its standing height, and is more than 0.5 cm below on
   17–68 % of a clip's frames (05_02: 68 %, 05_06: 44 %). The upper level follows the robot's low pelvis and drags the
   feet along; an unreachable target rewards pushing into the floor.

A fourth finding is **not** changed here: the adaptive learning rate sits at its 1e-5 floor from iteration 0 for
82–93 % of iterations, clean runs too. With a policy std of ≈ 0.05 over 35 action dims, even a tiny mean change gives
a KL above 2 × `desired_kl` = 0.018, so the schedule keeps halving. The values are the paper's Tab. 2, so they stay;
it is noted as a possible reason for slow late training.

## Decision

| Part | Before | Now | Why |
|---|---|---|---|
| Failure | torso off track (ψ = 1) or non-finite body position | also non-finite or runaway joint velocity (any joint > 100 rad/s), root linear velocity (> 20 m/s) or root angular velocity (> 50 rad/s), at any ψ | a diverging env is reset before its state reaches the observations. The limits are 3–7 × the peaks in all 200 S4 rollouts of the seed study, falls included (50 Hz finite differences: joints 28 rad/s, root 2.8 m/s and 18 rad/s) |
| Observation | raw | `nan_to_num`, then clipped to ±100 | backstop for anything item 1 misses; the largest normal entries are joint velocities (≈ 28 rad/s) |
| Actions | unbounded | joint part clipped to ±10 (q_stand + 5 rad, then the actuator range as before, so no reachable target is lost); wrench part clipped to ±6 (≤ 2.9 × body weight, ≤ 295 Nm per axis). The clipped action is what is stored as $a_{t-1}$ and enters the reward | a bound, not a behaviour change: the largest wrench action in the 200 S4 rollouts was 5.4 (267 Nm); force stayed below 1.7 |
| Logging | — | `/track/blowups` = envs reset for non-finite or runaway state per step; body-error / reward logs over the other envs | see blow-ups directly instead of inferring them from NaN logs |
| Vertical offset | $z_\text{nom}$ fixed at $p = 0$ | $z_\text{nom}(p)$ recomputed from $g(p)$ whenever $p$ changes (lowest foot target exactly on the floor over the clip), and $p_z$ projected to $[0, \delta_z]$ | a foot target never goes under the floor; $p_z$ can still raise the character. The gradient treats $z_\text{nom}(p)$ as a constant (it is a min over frames) |

The MuJoCo backend (`sim/mujoco/tracking_env.py`) gets the same rules (constants `ACT_CLIP`, `OBS_CLIP`, `RUNAWAY` live
there and the Isaac Lab env imports them), so a policy still runs unchanged in the sim-to-sim check.

Also added, for disk space on the shared server (95 % full, a 20000-iteration run was 6.7 GB): `train.py --save-every N`
(checkpoint and `p_N.npz` interval) and `p_latest.npz`, written every iteration, which pairs with the final model.

## Consequences
- New runs: `is_{s2,s3}_fix_seed{1..5}`, same budget as the seed study (4096 × 24 × 20000, paper init, S3 η = 1e-4),
  checkpoints every 250 iterations.
- Old checkpoints still load and evaluate, but `play.py` now uses the new env: clipped actions and observations, and
  for S3 `--params` a recomputed $z_\text{nom}(p)$, so an old S3 policy would see a slightly different reference than
  it was trained on. The old S4 numbers were made before this change and stay as they are.
- Deviations from the paper added: the failure rule on velocities, the clips, and the $p_z \ge 0$ / floor rule.
  None of these values is given in the paper.
