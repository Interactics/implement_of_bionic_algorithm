# 2026-12-09 — S1b: kinematic baseline on G1 (IK of $g_t$ + Tab. 3 metrics)

**Blocks changed:** new C3 Metrics (`Reactor/core/metrics.py`), R2 gets `sim/mujoco/ik.py`, `kinematic_baseline.py`, `g1.build_reference()` (architecture.md §4).

## Big picture
S1a gives target frames $g_t$ for 14 bodies, not a robot pose. S1b finds the G1 pose $q_t$ (free root + 29 joints) that comes closest, frame by frame, ignoring physics:
$$q_t = \arg\min_q \sum_b w_b\Big(\|x_b(q) - x^b_{g,t}\|^2 + w_R^2\,\|\mathrm{Log}(R_b(q)^T R^b_{g,t})\|^2\Big)\quad \text{s.t. joint limits}$$
This is (1) the **kinematic baseline** that ReActor must beat (paper Tab. 3/4) and (2) the start states for PPO in S2.

## What
- `core/metrics.py`: Tab. 3 from per-frame arrays (sim-agnostic), same definitions as phase 1; reference contact from the source feet (low + slow).
- `sim/mujoco/ik.py`: damped least squares on the stacked 6D error ($w_R = 0.3$ m/rad, root pair ×3), warm start from the previous frame, clamp to limits. Root pose starts each frame at the pelvis target.
- `sim/mujoco/kinematic_baseline.py`: IK → MuJoCo probe (deepest floor contact, deepest self contact off the same chain, foot spheres' gap and xy) → metrics, saves `Reactor/outputs/s1b_ik/<clip>/ik.npz` + `overlay.gif` (robot over the orange $g_t$) + `robot.gif` (robot only).

## Results (p = 0, all 5 clips, 14 s total on the M1)
| Clip | Pos. err mean / max | Rot. err | Ground pen. | Self pen. | Foot slide | Foot float |
|---|---|---|---|---|---|---|
| 02_01 walk | 4.8 / 11.6 cm | 5.3° | 0 % | 40 % / 1.9 cm | 13.1 cm/s | 3.0 cm |
| 07_01 walk | 4.3 / 9.4 cm | 5.4° | 0 % | 10 % / 1.5 cm | 12.3 cm/s | 3.4 cm |
| 05_02 dance | 4.5 / 17.7 cm | 9.9° | 3 % / 1.3 cm | 2 % / 3.3 cm | 8.6 cm/s | 1.9 cm |
| 05_06 dance | 4.8 / 46.2 cm | 9.9° | 11 % / 1.6 cm | 0 % | 18.4 cm/s | 1.9 cm |
| 60_01 salsa | 4.5 / 15.1 cm | 7.0° | 12 % / 2.8 cm | 0 % | 8.8 cm/s | 1.3 cm |

![05_06 on G1](media/2026-12-09-s1b-05_06-strip.png)

## Findings
- **Arms carry most of the error** (07_01: legs/pelvis ≈ 2 cm, arms 6–8 cm). One global scale $s$ can't fit both G1's shorter arms and its legs; per-pair $p_\text{pos}$ is exactly what S3 can tune.
- **Walks self-collide** (02_01: 40 % of frames, legs/ankles brushing, 1.9 cm deep), like T0 found on the XM430. Kinematics has no idea of collisions.
- **Feet float during stance** (1.3–3.4 cm): $z_\text{nom}$ lifts the clip so the *lowest* ankle frame touches the floor, so the other stance frames hover. That is the residual $p_z$ is meant to fix.
- **05_06 at 1.6 s is beyond G1**: the dancer bends the torso far forward; G1's waist pitch stops at 0.52 rad (30°), torso is 25° off and the hands miss by up to 46 cm. A morphology limit, not a solver problem.
- **IK local minimum fixed**: in 05_02 (3.4–6.8 s) the warm start pinned the left arm at three joint limits (50 cm error). A fresh solve from `qpos0` reaches 7 cm, so frames worse than 10 cm are re-solved from `qpos0` and the better result is kept (max error 50 → 17.7 cm).

## Compared with phase 1 (humanoid, 07_01)
Phase-1 IK: ground 12 % / self 10 % / slide 44.9 cm/s / float 1.5 cm. G1: ground 0 % / self 10 % / slide 12.3 cm/s / float 3.4 cm. Not a fair robot comparison: phase 1 grounded with the 5th percentile foot height (some penetration allowed), here $z_\text{nom}$ allows none (so more float), and the G1 tracks 6D frames instead of 17 points.
