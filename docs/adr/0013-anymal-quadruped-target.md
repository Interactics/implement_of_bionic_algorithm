# ADR 0013 · ANYmal as a second target: human motion onto a quadruped

**Status:** accepted (2026-12-15, user: "진행해."), implemented the same day; runs `is_lower_anymal_seed1`,
`is_bilevel_anymal_seed2` started 16:36 CET. Deviations from the proposal are in "As implemented" at the end.

Terms: *lower level* = RL tracking only, $p = 0$; *bilevel* = lower + upper level with TTSA.

## Context
On the G1 the lower level and the bilevel method track about equally (20k, ADR 0012 runs: body error against $g(0)$
7.91 vs 7.53 cm, upper loss $\mathcal L$ 1.80 vs 1.34, one seed each). Our guess is that the G1 is close to human
proportions, so the IK reference is already feasible and $p$ has little to correct. The paper's Sec. 7.3 retargets the
same human motions onto **ANYmal D (50 kg, 12 DoF)** to show a large embodiment gap, and notes that then "more nuanced
reward tuning becomes necessary" and that ANYmal can give up tracking to reduce the external force.

**What Fig. 4 shows (read from the figure, not described in the text):** the ANYmal nominal configuration is
**upright on its hind legs**. The base is paired with the human trunk, the hind legs with the legs, the front legs with
the arms (spread sideways like the T-pose arms). So the task is: a quadruped standing and moving on two point feet,
helped by the root wrench.

Installed on 2026-12-15 (devlog `2026-12-15-anymal-setup.md`): Menagerie **ANYmal C** (44.97 kg, 12 DoF), USD,
`check_anymal.py` (loads and stands on four legs in MuJoCo and Isaac Lab; Isaac response more damped).

## Decision (proposed)

**D1. Robot: ANYmal C stands in for D.** Menagerie has no MJCF of D; C has the same joint layout and actuators
(Isaac Lab's own C and D configs differ only in the USD). Mass 45 vs 50 kg. Stated in the report.

**D2. Correspondences and nominal pose as in Fig. 4 (upright).** 11 pairs:

| SMPL | ANYmal C |
|---|---|
| pelvis (root pair) | `base` |
| spine3 (chest) | `base` (second frame on the same body, position offset from the nominal calibration) |
| L/R thigh, L/R shin | `LH/RH_THIGH`, `LH/RH_SHANK` |
| L/R upper arm, L/R forearm | `LF/RF_THIGH`, `LF/RF_SHANK` |
| L/R foot | hind foot site (end of `LH/RH_SHANK`) |

Nominal: base pitched so the front end points up, hind legs straight down, front legs out to the sides as far as the
joints allow (HAA range −0.72…0.49 rad limits this; the nominal calibration of eq. 8 absorbs the rest). No hand,
head or neck pairs. `FEET` = the two hind feet. Scale $s = h_\text{target}/h_\text{source}$ from the upright height.
*Open detail:* whether one body may appear in two pairs in our code (pelvis and chest both on `base`); if not, the
chest pair is dropped and the root pair carries the trunk.

**D3. Code: one robot config, selected by `--robot {g1,anymal_c}`, G1 behaviour unchanged.**
`Reactor/robots/<name>/config.py` provides PAIRS, FEET, nominal pose, root height, mass, stand pose, MJCF path;
`sim/mujoco/g1.py`, `ik.py`, `tracking_env.py` constants, the Isaac env (NJ, OBS_DIM, 33.3 kg, body names, foot
geoms for the strict contact) and the evaluation read them from the active config instead of importing
`robots.g1`. Acceptance for the refactor: `check_port` and all self-checks pass, and a G1 rollout of
`is_lower_adr12_seed1/model_19999.pt` reproduces its `s4_adr12` numbers.

**D4. Actuation and contact for ANYmal.** Keep the MJCF values as the starting point (kp 100, 80 Nm, joint damping 1,
friction loss 0.1) but first resolve the Isaac/MuJoCo mismatch found in the setup check (suspected double damping).
If the robot cannot hold the upright pose at kp 100 even with the wrench, raise kp (ANYdrive allows it; G1 uses 500)
and record the value. Wrench scale: half the body weight per unit action, as for the G1 (uses the config mass).

**D5. Loss and reward unchanged at first.** Tab. 1 weights, $w_x = 10$, $w_R = 1$, full orientation error. The
paper's swing/twist split (after eq. 16) and any reward retuning come only if the first run shows a specific
problem; each such change is logged as an amendment here.

**D6. Runs.** After a short smoke test: lower level (seed 1) and bilevel (seed 2, `--warmstart 1000`,
$\eta = 10^{-4}$), 20000 iterations, the same five clips, `--init paper`. Evaluation as in ADR 0012 plus the mean
and maximum root wrench, because the paper's ANYmal case is about the trade-off between tracking and external
force. Estimated 6–8 h for the pair.

## Consequences
- The refactor touches the env, IK and evaluation: a G1 regression check is part of the work (D3).
- Expected outcome is uncertain. The upright quadruped is far from a stable gait; the policy may lean on the wrench
  or give up tracking, as the paper reports. Either result answers the question whether a larger embodiment gap
  widens the lower level / bilevel difference.
- Metrics defined for humanoid feet (ankle and toe geoms) need an ANYmal version (one sphere per foot).
- Old G1 checkpoints stay valid (observation layout for `--robot g1` is unchanged).

## Alternatives considered
- **ANYmal on four legs with a different pairing** (arms → front legs on the ground): not what the paper shows, and
  human walking has no four-legged contact pattern to follow.
- **Dog mocap onto ANYmal:** natural correspondences, but a new dataset and not the paper's experiment.
- **ANYmal D from the ANYbotics URDF:** closer to the paper, needs a URDF → MJCF conversion (meshes in `.dae`); the
  kinematic difference to C is small. Can follow later if wanted.

## As implemented (2026-12-15)
- **D3:** the robot is selected by the environment variable `REACTOR_ROBOT` (`g1` default, `anymal_c`), read once in
  `Reactor/robots/active.py`; no `--robot` flag (some scripts parse `sys.argv` by hand). Other robots write to
  `Reactor/outputs/s1b_ik_<name>/` and `isaaclab/usd_<name>/`. The MuJoCo training env (Mac backend) stays G1-only.
  Regression: all self-checks and `check_port` (max diff 2.38e-07) pass; G1 `is_lower_adr12_seed1/model_19999.pt`
  gives 7.99 cm (07_01) and 7.05 cm (60_01), inside the range of its three earlier rollouts (7.41–8.36, 6.85–7.10).
- **D2:** 9 pairs, no chest pair (the base is the only trunk body; `TORSO = 0`). Pairs sit on THIGH (hip) and SHANK
  (knee) bodies; there is no foot body, so the foot is the sphere at the end of the hind shank
  (`FOOT_POINT`, `reference.vertical(..., foot_off)`).
- **Nominal front legs:** all four legs hang straight down (HFE = π/2). The front legs cannot spread sideways there
  (HAA turns about the vertical, range −0.72…0.49 rad), so *for the calibration only* the front-leg frames are rotated
  ±90° about the forward axis around the hip (`VIRTUAL`): the frames a T-pose arm would have. Human arms hanging down
  then map exactly onto front legs hanging down, arm swing onto HFE, without a twist offset. Without this the
  arms-down pose would carry a 90° twist error on four pairs.
- **Scale:** $s$ = root height ratio as in the paper, with the base centre as root: $s = 1.06$. The legs are 0.6 m
  against a scaled human leg of ≈ 0.9 m, so the references are far from feasible: IK position error 7.4–13.3 cm
  (G1: 4.3–4.8 cm), $z_\text{nom}$ ≈ 9–10 cm, IK foot float 9–14 cm on contact frames. Left as is: this is the
  embodiment gap the experiment is about, and $p_\text{pos}$ (δ = 0.5 m) can shift the offsets.
- **Heading in the observation:** yaw of $R R_0^\top$ with $R_0$ the nominal root orientation (identity for the G1);
  the upright base has its x axis vertical, so the yaw of $R$ itself is undefined.
- **D4:** the Isaac response was more damped because the converted USD keeps the MJCF's passive joint damping
  (1 Nms/rad) and the drive kd added it again. With drive kd = 0 the HFE step response matches MuJoCo to 1 mrad
  (0.04 / 0.1 / 0.3 s). Four-legged standing still differs by 6 mm (contact settings). kp stays 100 for the first runs.
- **Init:** joints ~ N(nominal, σ²) clipped to the joint limits (ANYmal's ctrl range is ±6.28 rad; no change for G1).
- Smoke test (30 it, 4096 envs): 0.47 s/it, 0 blow-ups, `Upper/loss` 21 → 19, $p$ updates after the warm start.
