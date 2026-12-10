# 2026-12-09 — S2b: one PPO tracking policy for all 5 clips (p = 0)

**Blocks changed:** none (same env, reward and PPO as [S2](2026-12-09-s2-ppo-tracking.md)); run `all5`.

## What
`-m Reactor.train --iters 2000 --clips 07_01 02_01 05_02 05_06 60_01 --run all5`: two walks, two dances, salsa in one policy, clips drawn by failure rate (ADR 0007). 32 envs × 96 steps, 2.4 s/iteration, 80 min on the M1. Evaluated every clip from frame 0 with checkpoint 1999 (the sweep 1400–1999 showed the same pattern at every checkpoint).

## Results (from frame 0, deterministic)
| Clip | Finished? | Body err (IK) | Root force | Self-pen. (IK) | Slide (IK) | Float (IK) |
|---|---|---|---|---|---|---|
| 07_01 walk | yes, 2.6 s | 8.2 (4.3) cm | 3.9 % | 0 (10 %) | 16.2 (12.3) cm/s | 0.5 (3.4) cm |
| 02_01 walk | yes, 2.8 s | 9.0 (4.8) cm | 5.3 % | 0 (40 %) | 16.0 (13.1) cm/s | 0.5 (3.0) cm |
| 05_02 dance | fell at 5.5 / 9.4 s | 10.4 (4.5) cm | 8.8 % | 0 (2 %) | 15.0 (8.6) cm/s | 0.6 (1.9) cm |
| 05_06 dance | fell at 0.6 / 7.4 s | 24.8 (4.8) cm | 39 % | 0 (0 %) | 50.6 (18.4) cm/s | 0.7 (1.9) cm |
| 60_01 salsa | fell at 4.0 / 37.4 s | 13.3 (4.5) cm | 12.8 % | 0 (0 %) | 15.8 (8.8) cm/s | 0.4 (1.3) cm |

Metrics are over the frames before a fall.

## Findings
- **Walks got better by sharing** with the dances: 07_01 8.2 cm and 3.9 % root force (S2 alone: 9.0 cm, 9.2 %).
- **Dances are not solved.** The policy tracks pieces (training starts at random frames, fail rate ≈ 1 %), but from frame 0 it can't chain them: 05_02 holds 5.5 s, salsa 4 s.
- **05_06 fails at once** and leans on the wrench (39 % of weight). It is the clip with the 150 cm kick and the forward bend beyond G1's 30° waist limit (S1b): the reference itself is out of reach. This is the case S3's $p$ (and the paper's large dataset) is meant for.
- **Physics still removes the IK artifacts everywhere**: self-penetration 0 on all clips (IK up to 40 %), floating ≤ 0.7 cm (IK up to 3.4 cm); the price is tracking error (8–25 cm vs 4.3–4.8 cm) and more sliding.
- 80 min ≈ 6 M samples; the paper uses ≈ 2 B. Dances need far more data → Isaac Lab on the RTX 5090.
