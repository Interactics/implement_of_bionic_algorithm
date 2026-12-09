# 2026-12-06 — Toy T0: see the artifacts (paper Sec. 1 + Tab. 3)

**Blocks changed:** none in the main pipeline. New stand-alone toy `toys/t0_artifacts.py` (Evaluation block, Tab. 3 metrics).

## Why
Start of a toy-project series, one small project per paper part (T0 Intro … T6 mini ReActor, T7 hexapod / stick insect).
T0 shows, with numbers, the problem the paper fixes: what a purely kinematic retarget produces, before any bilevel optimization.

## What
Same CMU 07_01 walk on the 12-DoF XM430 biped from the `robot_sim` repo (robot, IK reference and `track_v1` policy are read from there; set `ROBOT_SIM` if needed), measured three ways:

| | Ground pen. | Self pen. (left vs right leg) | Foot sliding | Foot floating | Fell |
|---|---|---|---|---|---|
| A IK reference (no physics) | 0 | 30 % of frames, 9 mm | 0 | 0 | – |
| B IK angles, open-loop physics | 0 | 3 %, 3 mm | 52 mm/s | 0.7 mm | 1.96 s |
| C `track_v1` RL tracking | 0 | 0 | 11 mm/s | 0 | no |

Contact state from the reference (as in the paper), nominal robot, 10 s.

## Takeaways
- A looks clean only because the IK pins the stance foot (a prescribed contact pattern). Kinematics doesn't know about collisions, so the swing foot passes through the other ankle/shin.
- B: the same angles in physics fall after 2 s, so the reference is dynamically infeasible.
- C: tracking inside physics removes the collisions, but only the policy adapts; the reference itself stays wrong. ReActor also changes the reference (parameters p). T6 will compare against this table.
- Self-penetration uses convex hulls of the meshes, so it may be slightly overestimated.
- C's 11 mm/s differs from the 43 mm/s in robot_sim's README: there, contact came from the touch sensors and 64 randomized robots.
