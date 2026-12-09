# 2026-12-09 — S1a: retargeting parameterization on G1 (paper Sec. 5, eqs. 8–14)

**Blocks changed:** new core blocks C1 Source motion (`Reactor/core/motion.py`), C2 Reference mapping (`Reactor/core/reference.py`); R1 gets `robots/g1/config.py`; R2 gets `sim/mujoco/g1.py`, `show_reference.py` (architecture.md §4).

## Big picture
ReActor's reference is **not** a joint trajectory. It is a set of target body frames $g_t = \{x^b_{g,t}, R^b_{g,t}, v^b_{g,t}, \omega^b_{g,t}\}$, one per source-target body pair $b$, computed from the human motion $m_t$ and the parameters $p$. The policy (S2) tracks these frames; the upper level (S3) moves $p$. IK is only the baseline (S1b).

## What
1. **Body pairs** (14, sparse): pelvis (root), spine3 → `torso_link`, hip/knee/ankle → `hip_yaw` / `knee` / `ankle_roll` links, shoulder/elbow/wrist → `shoulder_yaw` / `elbow` / `wrist_yaw` links. Rule: SMPL joint $j$'s frame is the bone starting at $j$, so it pairs with the G1 link carrying that segment. G1 has no neck, so SMPL neck/head stay unpaired.
2. **Nominal poses**: SMPL rest pose rotated to z-up facing $+x$; G1 in a T-pose (shoulder roll $\pm\pi/2$, elbow 1.432 rad = straight; at 0 the G1 elbow is bent 90°).
3. **Calibration** (eqs. 8–9): $s = h_\text{target}/h_\text{source}$, $x^b_\text{nom} = (R^b_\text{src})^T(x^b_\text{tgt} - s\,x^b_\text{src})$, $R^b_\text{nom} = (R^b_\text{src})^T R^b_\text{tgt}$.
4. **Mapping** (eqs. 10–13) for every frame, and **projection** (eq. 14) onto $\|p^b_\text{pos}\| \le \delta_\text{pos}$, $\|p^b_\text{ori}\| \le \delta_\text{ori}$, $|p_z| \le \delta_z$.
5. **$z_\text{nom}$**: one offset per clip so that no paired foot frame goes below its nominal height and the lowest one touches it (PHC-style approximation of the paper's "following prior work").

## Checks
| Check | Result |
|---|---|
| SMPL nominal pose → G1 T-pose bodies in MuJoCo, $p = 0$ | exact (assert) |
| eq. 12 vs finite difference of eq. 10, random $p$ | max 2.4 cm/s |
| projection (eq. 14) | on the ball boundary, inner points untouched |
| 07_01 walk | $s = 0.853$, $z_\text{nom} = +5.8$ cm, root 0.797 m (G1 nominal 0.793), ankle frame 3.6–23.7 cm |

Nominal check: orange target frames (with r/g/b axes) sit on the G1 T-pose bodies.

![nominal](media/2026-12-09-s1a-nominal.png)

07_01 walk: orange = $g_t$ for G1 (14 frames; the line into the chest starts at `torso_link`'s origin, which is at the waist), blue = raw source skeleton.

![reference strip](media/2026-12-09-s1a-reference-strip.png)

## Notes
- Without the SMPL+H body model the source rest skeleton is still approximate (ADR 0002); the nominal calibration absorbs most of it, $p$ can absorb the rest later.
- Angular velocity uses a central difference, like `np.gradient` for linear velocity; a forward difference gave 34 cm/s mismatch in eq. 12.
- Bug caught by the check: $z_\text{nom}$ first used the min over feet, leaving the other foot 1.6 cm under its nominal height; it must be the max.
- `core/` is numpy for now. For Isaac Lab the same functions get batched over envs in torch (S2/S3 decide).

## All five clips
Same command with the clip path. GIFs in `Reactor/outputs/s1a_reference/<clip>/reference.gif` (git-ignored, 5–70 MB).

| Clip | Frames (120 fps) | $z_\text{nom}$ | Root height mean | Ankle frame max |
|---|---|---|---|---|
| 02_01 walk | 343 | +4.0 cm | 0.783 m | 21.8 cm |
| 07_01 walk | 316 | +5.8 cm | 0.797 m | 23.7 cm |
| 05_02 modern dance | 1123 | +4.5 cm | 0.793 m | 19.9 cm |
| 05_06 modern dance | 885 | +3.1 cm | 0.801 m | **150.3 cm** |
| 60_01 salsa | 2242 | +2.9 cm | 0.741 m | 20.1 cm |

$s = 0.853$ for every clip (approximate SMPL skeleton, same for all actors until the body model is used). All $z_\text{nom}$ are positive: every AMASS clip has its feet a few cm too low for G1 after scaling.
05_06 at 1.4 s is a leg kick with the torso bent down: left ankle frame 1.5 m up, hands 5–9 cm above the floor. Hardest clip for tracking; the salsa is the longest (18.7 s) and the lowest stance (root 5 cm under nominal).

![05_02](media/2026-12-09-s1a-05_02-strip.png)
![05_06](media/2026-12-09-s1a-05_06-strip.png)
![60_01](media/2026-12-09-s1a-60_01-strip.png)
