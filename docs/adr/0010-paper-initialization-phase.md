# ADR 0010 · The paper's learned initialization with phase $\psi$ instead of RSI (Isaac Lab)

**Status:** accepted (2026-12-10, user: "그러면 지금 그냥 페이즈 베리어블 넣고 학습 하는게 낫겠는데?"), implemented
behind `--init paper`; RSI stays the default (`--init rsi`) so older runs reproduce.

## Context
ADR 0007 replaced the paper's initialization with RSI from the S1b IK poses ($\psi = 1$ always), to save samples on the
M1. ADR 0004 and 0007 both said to revert this before the final experiments; ADR 0008 kept RSI for S3 and re-solves IK
every 100 iterations as $p$ moves. On the workstation the sample budget is no longer the constraint (≈ 3 B samples per
night), so the deviation has no reason left, and it matters most for S3: with RSI the start states come from IK of
$g(p)$, which the paper avoids on purpose ("Instead of resolving this mismatch with inverse kinematics, we directly
learn the initialization with RL").

## Decision
Paper Sec. 6, "Initialization", implemented in `Reactor/sim/isaaclab/g1_tracking_env.py` (`cfg.init = "paper"`):

| Part | Paper | Here |
|---|---|---|
| Root at reset | root state of the source character | reference root pair $g$ (pos + rot) at a random frame $f$; pelvis lifted to ≥ 0.80 m so the straight T-pose legs start above the floor; velocity 0 |
| Joints at reset | Gaussian around the nominal robot configuration | $q \sim \mathcal N(q_\text{T-pose}, \sigma^2)$, $\sigma = 0.1$ rad, clamped to the actuator range; $\dot q = 0$ |
| Phase | $\psi_t$ rises linearly 0 → 1 at the episode start; reference paused meanwhile | $\psi_t = \min(1, t / T_\psi)$, $T_\psi = 1$ s (50 steps); frame index frozen at $f$ while $\psi < 1$; $\psi_t$ is the last observation entry (was the constant 1) |
| Reward | body tracking terms and root force/torque penalties scaled by $\psi_t$ (Tab. 1) | same, via the existing `psi` argument of `core/reward.py` |
| S3 data | segments with $\psi_t < 1$ excluded from $\mathcal D$ | same; `refresh_ik()` is a no-op (no IK start poses) |
| Termination | torso reward below a threshold | torso error > 0.5 m / 1 rad as before, **off while $\psi < 1$** (the robot starts away from the reference by design) |
| Episode cap | — | 10 s + $T_\psi$ |

Values the paper does not give, chosen here: $T_\psi = 1$ s, $\sigma = 0.1$ rad, zero start velocities, the pelvis
height floor, and no termination during the ramp. Nominal configuration = the T-pose of `robots/g1/config.py` (the one
used for the Sec. 5 calibration).

Runs: `is_s2_paper` ($p = 0$) and `is_s3_paper` (TTSA, $\eta = 10^{-4}$), 20000 it × 4096 envs × 24 steps from scratch
(the paper's Tab. 2 budget). The RSI runs `is_s2_long` / `is_s3_long` were stopped at 11278 / 9083 it and kept as the
RSI comparison.

## Consequences
- S2 and S3 no longer depend on S1b IK for training; `ik.npz` is still read for the clip lengths and by the MuJoCo eval.
- Evaluation: `play.py --init paper` (Isaac) shows the $\psi$ phase from frame 0. The MuJoCo replay in `ckpt_videos.py`
  still starts from the IK pose with $\psi = 1$, i.e. tests tracking mode only; it remains the sim-to-sim check.
- Learning the entry phase costs samples; if 20000 it is not enough, compare against RSI at equal iterations before
  changing $T_\psi$ or $\sigma$.
- The MuJoCo env (`sim/mujoco/tracking_env.py`) still has RSI only.

## Amendment (2026-12-11): optional grounded starts
Hoyeon pointed out that the learned init can start an episode in the air: the root comes from the source, so a start
frame inside 05_06's split jump (f ≈ 453–483, source pelvis up to 1.0 m) places the robot 20 cm above standing height
with zero velocity, and the paused reference asks it to hold a pose with no support. The final S2 policy lands within
0.24 s and does not hover on the wrench (`play.py --start 467`), and it still learned the jump itself when tracking from
frame 0 (pelvis 0.78 → 0.96 m, wrench ≤ 5 % body weight), but that ψ second is wasted.
`--grounded-start` (`cfg.grounded_start`, default off, so `is_*_paper` reproduce) samples start frames only where the
source's lower ankle frame is within `ground_tol` = 10 cm of its standing height (computed once at $p = 0$). 5 cm would
also drop 24 % of 07_01 (toe-off lifts the ankle up to 8 cm in stance); 10 cm drops only 6 % of 05_06 and no walk frames.
Not in the paper.
