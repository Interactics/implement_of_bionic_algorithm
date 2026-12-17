# 2026-12-15: ANYmal setup (no training)

User: "일단 학습시키지는 말고, 논문처럼 ANYMAL 로봇 할 수 있게 환경만 설치해놔."

## What the paper does (Sec. 7.3, Fig. 4)
Human motion (the same SMPL source) is retargeted onto **ANYmal D (50 kg, 12 DoF)**; Fig. 4 shows the semantic
correspondences and the nominal configuration. The paper notes that with the larger embodiment gap more reward tuning
is needed, and shows a case where ANYmal gives up tracking to reduce the external force. For robots with fewer DoF it
suggests a swing/twist split of the orientation loss (after eq. 16).

## Installed
- `Reactor/robots/anymal_c/`: MuJoCo Menagerie `anybotics_anymal_c` at commit c78175e (16 MB; `SOURCE.txt`).
  **ANYmal C stands in for D**: Menagerie has only B and C. C is 44.97 kg, 12 DoF, same leg layout.
- `Reactor/robots/anymal_c/config.py`: joint and body names, standing pose (the MJCF has no keyframe; pose from
  Isaac Lab's ANYMAL_C_CFG), `STAND_HEIGHT = 0.535`. PAIRS and the nominal pose are not defined yet.
- `Reactor/sim/isaaclab/assets.py`: `anymal_c_cfg()` (kp 100, effort 80 Nm from the MJCF; kd = joint damping 1),
  own USD cache `Reactor/outputs/isaaclab/usd_anymal_c/` so the G1 cache hash is untouched (checked: unchanged).
- `Reactor/sim/isaaclab/convert_usd.py [anymal_c]`; USD converted.
- `Reactor/sim/isaaclab/check_anymal.py`: kitless Isaac Lab scene with 16 ANYmals vs MuJoCo.

## Check results
| Check | Isaac Lab | MuJoCo |
|---|---|---|
| Joints / mass | 12 / 44.97 kg | 12 / 44.97 kg |
| Standing 2 s, base z (start 0.535 m) | 0.502 m | 0.508 m |
| Standing, max joint error | 0.168 rad | 0.138 rad |
| HFE step +0.3 rad, front legs, after 0.04 / 0.1 / 0.3 s | 0.100 / 0.333 / 0.227 | 0.107 / 0.382 / 0.212 |

The robot loads and stands in both. Not identical: Isaac overshoots less and sags 6 mm more.

## Open (before any training; needs an ADR)
- The Isaac response is more damped: possibly the MJCF joint damping is imported as passive damping *and* set as drive
  kd (double), or the contact settings (MJCF: elliptic cone, impratio 100; our Isaac scene: pyramidal, impratio 1).
- kp = 100 is soft (0.14 rad sag while standing); the G1 uses 500.
- PAIRS human → quadruped and nominal pose (Fig. 4), swing/twist orientation loss, feet for contact metrics.
- Robot-specific constants in the env, IK, metrics (NJ = 29, 33.3 kg, body names) must become per-robot config.
- ANYmal D itself would need its URDF (ANYbotics) converted to MJCF: a further download.

## ADR 0013 implemented, runs started (15:30–16:40)

User: "애니말 돌려보자" → ADR 0013 proposed → "진행해."

- **Fig. 4:** ANYmal is upright on its hind legs (base = trunk, hind legs = legs, front legs = arms).
- **Robot selection:** `Reactor/robots/active.py` (`REACTOR_ROBOT=g1|anymal_c`). `sim/mujoco/g1.py`
  (nominal pose with `ROOT_QUAT`, `VIRTUAL`, `foot_points`, `feet_spec`), `core/reference.vertical(foot_off)`,
  `sim/isaaclab/g1_tracking_env.py` (NJ from the model, heading from $R R_0^\top$, mass, output suffix, init clipped
  to joint limits), `assets.py` (`joint_table`, `anymal_c_cfg`, `robot_cfg`), `kinematic_baseline.py`,
  `eval_tracking.py`, `s4_isaac.py`, `show_reference.py`, `check_port.py`, `check_anymal.py`.
- **G1 regression:** self-checks pass, `check_port` 2.38e-07, G1 rollouts within the range of the earlier ones.
- **Damping:** drive kd = 0 for ANYmal (USD already has the passive damping). Step response then equals MuJoCo
  (0.108 / 0.383 / 0.213 rad vs 0.107 / 0.382 / 0.212 at 0.04 / 0.1 / 0.3 s).
- **ANYmal IK** (`Reactor/outputs/s1b_ik_anymal_c/`), position error mean / max [cm], rotation [deg], float [cm]:
  07_01 7.4 / 14.7, 8.8, 9.0 · 02_01 7.9 / 13.4, 8.3, 11.1 · 05_02 10.2 / 56.0, 23.5, 13.7 ·
  05_06 13.3 / 66.1, 31.2, 13.8 · 60_01 9.4 / 37.5, 18.6, 9.5. $s = 1.06$, $z_\text{nom}$ ≈ 9–10 cm.
- **Smoke test** `is_smoke_anymal` (30 it): runs, 0 blow-ups, 0.47 s/it; the untrained policy falls after 1.2 s.
- **Runs** (tmux `anymal_lower`, `anymal_bilevel`; `Reactor/outputs/logs/adr13/run.sh`): `is_lower_anymal_seed1`
  (`--upper-log`), `is_bilevel_anymal_seed2` (`--ttsa --eta 1e-4 --warmstart 1000`), 20000 it, started 16:36,
  0.88 s/it together, ETA ≈ 21:45 CET.

## ANYmal results (21:30–21:50)

Both runs finished 20000 iterations (≈ 21:30), no tracebacks, 0 blow-ups. Evaluation by tmux `anymal_eval`
(`Reactor/outputs/logs/adr13/eval.sh`): 3 Isaac rollouts × 5 clips → `Reactor/outputs/s4_adr13/`.

| Metric | IK | Lower level (seed 1) | Bilevel (seed 2) |
|---|---|---|---|
| Survived [%] | 100.0 | 82.77 | 82.52 |
| Body error vs $g(0)$ [cm] | 9.62 | 17.59 | 16.36 |
| Body error vs $g(p)$ [cm] | 9.62 | 17.59 | 16.78 |
| Upper loss $\mathcal L$ | 3.21 | 6.59 | 5.37 |
| Strict sliding [cm/s] | 26.56 | 23.68 | 8.70 |
| Loose sliding [cm/s] | 44.92 | 39.25 | 23.22 |
| Strict float [cm] | 7.31 | 0.11 | 0.12 |
| Ground penetration [% time] | 2.88 | 4.25 | 4.46 |
| Self-penetration [% time] | 0.33 | 0.00 | 0.00 |
| Helper force [% weight] / torque [Nm] | 0 / 0 | 10.86 / 22.02 | 12.20 / 21.10 |

Per clip (lower / bilevel), body error vs $g(0)$ [cm], $\mathcal L$, strict sliding [cm/s]:
07_01 19.47 / 14.15, 4.43 / 2.47, 34.9 / 6.5 · 02_01 16.16 / 13.02, 3.27 / 2.39, 43.9 / 5.0 ·
05_02 16.02 / 18.34, 7.38 / 5.89, 18.5 / 10.1 · 05_06 (both fall at ≈ 2 s in all 3 rollouts) 18.18 / 17.27,
12.48 / 11.16 · 60_01 18.09 / 19.00, 5.40 / 4.94, 12.6 / 11.8.

- The upright quadruped completes four of five clips with both methods; 05_06 (jumps) fails for both.
- Bilevel is better on $\mathcal L$ in every clip and clearly better on the two walks (body error and sliding);
  the lower level is slightly better against $g(0)$ on 05_02 and 60_01. One seed per method.
- Both lean on the helper wrench: 11–12 % of the body weight (G1: 0.3–0.5 %).
- Learned $p$: position 5–14 cm per pair (mean 9.9 cm), orientation 5–29°, $p_z = 0$; $z_\text{nom}$ rose 9.3 → 13.8 cm.
- Training end: `Upper/loss` 5.85 (bilevel) vs 6.63 (lower), episode length 217 vs 223 steps.
- Videos: `s4_adr13/videos/` (with the human, 960×540), `s4_adr13/videos_hd/` (1920×1080, `play.py --zoom 1.5
  --crf 14`, new options), `s4_adr13/mid_3000/` (checkpoint 3000). Dashboard: `DASH=anymal export.py`.

### Videos, third render (21:55)
The 1.5x close-up was too tight for the user. Re-rendered both final policies at 1920x1080, `--zoom 1.0`, `--crf 14`,
with `--human` again, into `Reactor/outputs/s4_adr13/videos_hd2/`. Same outcomes as before: four clips completed,
05_06 falls at 2.08 s (Lower level) and 2.02 s (Bilevel). The artifact now serves these files.
