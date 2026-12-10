# Isaac Lab backend (RTX 5090 workstation) — plan, see ADR 0009 (proposed)

Code arrives after the go on ADR 0009. Nothing here can be tested on the Mac.

## Install on the workstation (venv, no conda)
1. Check versions first: RTX 5090 needs Isaac Sim ≥ 5.1; Isaac Lab 3.0 pairs with Isaac Sim 6.x.
   Use the official cross-product compatibility table for the exact pair.
2. `uv venv ~/venvs/reactor-isaac --python <version Isaac Sim needs>`
3. Install Isaac Sim + Isaac Lab with pip/uv as in the Isaac Lab "pip installation" guide, then
   `uv pip install mujoco rsl-rl-lib tensordict` (mujoco: IK for RSI start poses).
4. Copy over: `dataset/`, `Reactor/outputs/s1b_ik/` (IK npz), the code (git clone).

## MuJoCo → Isaac Lab mapping
| MuJoCo (`sim/mujoco/tracking_env.py`) | Isaac Lab (`sim/isaaclab/g1_tracking_env.py`) |
|---|---|
| `G1TrackingEnv(VecEnv)`, 32 envs on CPU | `DirectRLEnv`, 4096 envs on GPU |
| `data.ctrl` position servos (kp 500) | articulation joint position targets (check gains vs MJCF) |
| `xfrc_applied[pelvis]` root wrench | `set_external_force_and_torque` on the pelvis |
| `data.xpos / xmat` of `PAIRS` bodies | `body_pos_w / body_quat_w` (names mapped in `assets.py`) |
| `reset_idx` + RSI from `ik.npz` | `_reset_idx` + same npz (joint order remapped) |
| `set_params`, `take_batch` (S3) | same methods, tensors stay on GPU |

## Run (planned)
`python -m Reactor.train --sim isaaclab --envs 4096 --steps 24 --clips 07_01 02_01 05_02 05_06 60_01 [--ttsa]`
