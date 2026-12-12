# 2026-12-11 — S4 evaluation on the workstation (Isaac Lab rollouts, Tab. 3)

**Blocks changed:** R6 `sim/isaaclab/play.py` (`--full`, `--no-wrench`, `--no-video`, qpos in the `--log` npz),
new `sim/mujoco/s4_isaac.py`, `sim/mujoco/eval_tracking.py` + `s4_compare.py` (root torque column).

## Why Isaac, not MuJoCo
`s4_compare` (MuJoCo) starts every policy from the IK pose with $\psi = 1$, which is not how the $\psi$ policies were
trained, and in a different simulator. Hoyeon asked to evaluate in the training simulator. Now: rollout in Isaac Lab
(same physics, same $\psi$ init, full clip, deterministic), record qpos in MuJoCo layout, then compute Tab. 3 with the
same MuJoCo kinematic `probe` as the IK baseline. Frames with $\psi < 1$ are left out of every metric.
`--no-wrench` zeroes the wrench only after $\psi = 1$ (first version zeroed it from $t = 0$: every $\psi$ policy fell
exactly at 0.98 s, i.e. it could not even get up; the paper allows the wrench during the entry phase).
The MuJoCo table (`outputs/s4/final/`) stays as the sim-to-sim reference.

## Result (Isaac, mean over 5 clips, final checkpoints; `outputs/s4/isaac/table.md`)
| method | survived | body err | root force | root torque | foot slide | float | floor pen. | self pen. |
|---|---|---|---|---|---|---|---|---|
| IK (kinematic) | 100 % | 4.6 cm | – | – | 12.2 cm/s | 2.3 cm | 5.2 % | 10.4 % |
| S2 ψ | **99.7 %** | 8.2 cm | 0.6 % | 8.3 Nm | 11.9 | 0.3 | 0.5 % | 2.3 % |
| S3 ψ | 86.0 % | 9.9 cm | 0.9 % | 13.2 Nm | 15.8 | 0.3 | 0.0 % | 2.4 % |
| S2 RSI (10000 it) | 82.5 % | 7.3 cm | 0.2 % | 5.1 Nm | 11.3 | 0.4 | 0.1 % | 2.1 % |
| S2 ψ, wrench off | 28.5 % | 13.2 cm | 0 | 0 | 19.0 | 1.3 | 0.5 % | 4.9 % |
| S3 ψ, wrench off | 33.1 % | 14.5 cm | 0 | 0 | 16.3 | 0.4 | 0.5 % | 2.0 % |
| S2 RSI, wrench off | 29.8 % | 11.6 cm | 0 | 0 | 25.6 | 1.2 | 0.5 % | 4.6 % |

Reading:
- Physics fixes IK's artifacts: floating 2.3 → 0.3 cm, floor penetration 5.2 → 0.5 %, self penetration 10.4 → 2.3 %,
  at the cost of body error 4.6 → 8 cm (vs the source-derived $g(0)$).
- All 5 clips are tracked to the end by S2 ψ (60_01 all 37 s). S3 ψ also finished 05_06 here, but with 17.7 cm error and
  8.7 % force: it fell at 3.0–3.4 s in earlier Isaac runs, so it is on the edge (MJWarp is not bit-deterministic).
- **Without the wrench every policy falls within 1–8 s.** The wrench is small on average (force < 2 %) but the torque is
  5–12 Nm and is needed. Expected for a retargeting policy (the paper also evaluates it with residual forces, Tab. 5);
  a wrench-free controller is the downstream step (Tab. 4).
- **Self penetration is not 0 in Isaac (2.2 %) while the MuJoCo replay of the same policies gives 0.1 %.** Cause:
  `assets.py` spawns the G1 with `self_collision=False`, so in the Isaac training physics arms and legs can pass through
  each other; MuJoCo collides all `collision`-class geoms. To get the paper's "physics removes self-penetration", the
  Isaac runs need `self_collision=True` (USD re-conversion + retraining). Proposed for the next runs.
- S3 ψ is not better than S2 ψ on any metric here (one seed).

Logs: `outputs/s4_isaac.log`, `outputs/s4_isaac_nowrench.log`, `outputs/s4_isaac_metrics.log`; rollouts in
`outputs/s4_isaac_rollouts/<method>/<clip>[_nowrench].npz`.

## Why S3 looks no better: error vs g(p) vs g(0)
Isaac rollouts, after ψ = 1 (env `err_pos` is against the current reference, i.e. $g(p)$ for S3):

| clip | S2 (g(0) = g(p)) | S3 vs g(p) | S3 vs g(0) |
|---|---|---|---|
| 07_01 | 9.3 cm | 6.9 | 8.8 |
| 02_01 | 8.0 | 7.4 | 9.4 |
| 05_02 | 7.4 | 5.7 | 7.2 |
| 05_06 | 8.0 | 17.1 | 17.7 |
| 60_01 | 8.1 | 6.5 | 8.0 |

The upper level does what it is meant to do: against its own reference S3 tracks better on 4 of 5 clips
(8.2 → 6.6 cm without 05_06). Measured against the source-derived $g(0)$ the gain is spent on moving away from the
source (p: 4.1 cm / 8.8° mean, arms 5–8.5 cm at shoulder/elbow/wrist, $p_z$ −3.2 cm), so fidelity ends equal to S2.
05_06 is a real regression; candidates: one shared $p$ fitted mostly to the other clips, the moving target costing the
policy (training reward 76 vs 91), and one seed on a borderline clip.

## Correction: bilevel 05_06 usually falls
Hoyeon remembered 05_06 failing for S3. Repeats in Isaac (same checkpoint, deterministic policy; MJWarp is not
bit-deterministic): S3 ψ finished 1 of 5 (falls at 3.30–3.38 s incl. the 1 s ψ phase), S2 ψ finished 3 of 3. With the
earlier runs: S3 2 of 8, S2 every run. The table above had used the lucky S3 run; `S3psi/05_06.npz` is now a typical
failing run (run 1), the others are in `outputs/s4_isaac_05_06_repeats/`. Updated S3 ψ 05_06: survived 31.5 %, body
16.0 cm (vs g(p) 15.6), force 3.9 %, torque 34.9 Nm, slide 37.7 cm/s. S3 ψ mean: survived 86.0 %, body 9.9 cm.
