# 2026-12-10 — Isaac Lab 3.0 port of the tracking env (ADR 0009)

**Blocks changed:** new `Reactor/sim/isaaclab/{assets.py, g1_tracking_env.py, check_port.py, check_asset.py}`;
`Reactor/train.py --sim isaaclab` (new `learn()` shared by both backends); docs `README.md`, `WORKSTATION.md`.

## What
- Workstation: Isaac Sim 6.2.0 → Isaac Lab 3.0.0, Python 3.12 venv. Read the v3.0.0 source before writing:
  quaternions are **xyzw**, data fields are `ProxyArray` (`.torch`), writers end in `_index`, joint targets go through
  `robot.actuators.target_command`, external wrenches through `robot.permanent_wrench_composer`, default physics is
  Newton/MJWarp.
- `assets.py`: G1 spawned from our own `g1.xml` with `sim_utils.MjcfFileCfg` (Isaac Lab's `G1_CFG` is a different,
  37-DoF G1). Gains from the MJCF: kp 500, kd from dampratio 1 (4.5–16 Nm·s/rad), effort 5–139 Nm, armature 0.01.
- `g1_tracking_env.py`: `DirectRLEnv` with the Mac MDP. References and IK start poses are padded per clip and kept on
  the GPU; everything is in MuJoCo joint order and frames. S3 hooks match the MuJoCo env, so `ttsa()` is unchanged.
  `take_batch` caps $|\mathcal D|$ at 16,384 random samples per iteration.
- `train.py --sim isaaclab`: `launch_simulation` → env → `RslRlVecEnvWrapper` → same `OnPolicyRunner` and callback.

## Checks
- Mac, `check_port.py` (isaaclab stubbed): on the same MuJoCo states the Isaac env's observation equals the MuJoCo env's
  (391 dims, max diff 1.6e-7, with a random joint permutation standing in for Isaac Lab's order); sim frames, frame
  lookup, RSI start conversion (wxyz → xyzw, local → world angular velocity), `set_params` and `take_batch` match.
  Found on the way: MuJoCo's `xpos/xmat` lag `qpos` by one 2 ms substep after `mj_step` (harmless, Mac-only).
- Mac training path still runs (1 iteration smoke test).
- Not checked: anything that needs Isaac Lab (asset import, physics, speed). That is `check_asset.py` on the workstation.
