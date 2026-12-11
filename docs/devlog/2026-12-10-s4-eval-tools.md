# 2026-12-10 — S4 evaluation tools (Tab. 3 comparison, helper force off)

**Blocks changed:** `Reactor/sim/mujoco/eval_tracking.py` (reusable `evaluate()`, `ik_metrics()`, `--no-wrench`,
`--no-gif`, full-clip evaluation); new `Reactor/sim/mujoco/s4_compare.py`.

## What
- `eval_tracking`: the 10 s training cap is lifted, so every clip is evaluated to its end (60_01 is 37 s).
  `--no-wrench` zeroes the 6 wrench actions (deadband(0) = 0): the policy must move the robot on its own.
- `s4_compare`: IK baseline + any number of policies (`--method NAME=ckpt[:p.npz]`) × clips →
  `table.md` (per clip + mean), `results.csv`, `s4.png`. Columns: survived [% of clip], body error vs $g(0)$ [cm],
  root force [% body weight], foot slide [cm/s], float [cm], floor and self penetration [% frames, depth].
  Isaac Lab checkpoints work unchanged (same obs/action layout).

## First table (Mac checkpoints, test run)
![](media/2026-12-10-s4-mac-test.png)

| mean over 5 clips | survived | body err | root force | slide | self pen. |
|---|---|---|---|---|---|
| IK (kinematic) | 100 % | 4.6 cm | – | 12.2 cm/s | 10.4 % frames |
| S2b (all5, it 1999) | 55 % | 13.1 cm | 14 % | 22.7 | 0 % |
| S2b, wrench off | 20 % | 15.3 cm | 0 | 20.8 | 0 % |
| S3 v2 (it 2950) | 51 % | 16.8 cm | 11 % | 28.6 | 0.5 % |
| S3 v2, wrench off | 25 % | 16.2 cm | 0 | 23.7 | 0 % |

Reading: physics removes IK's self-penetration (10 % → 0) and floating (2.3 → 0.5 cm) but the Mac policies lean on the
helper force; without it they survive 20–25 % of a clip. This is the number the workstation runs must improve.
Caveat: body error and slide are averaged only over the frames before a fall, so short rollouts look better than they
are; compare them only between rows with similar survival. Full log: `Reactor/outputs/s4_mac_test.log`.
