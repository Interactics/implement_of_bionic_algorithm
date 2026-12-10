# Isaac Lab backend (RTX 5090 workstation) — ADR 0009

Same MDP as `sim/mujoco/tracking_env.py` (obs 391, action 35, Tab. 1 reward, RSI, S3 hooks), on Isaac Lab 3.0 with
Newton/MJWarp on the GPU. **Step-by-step workstation guide: [WORKSTATION.md](WORKSTATION.md).**

| File | What |
|---|---|
| `assets.py` | G1 spawned from our own `Reactor/robots/g1/g1.xml` (MjcfFileCfg), PD gains read from the MJCF |
| `g1_tracking_env.py` | `G1TrackingEnv(DirectRLEnv)`, `G1TrackingEnvCfg`, `make_env()` |
| `check_port.py` | Mac, no Isaac Lab: env math vs the MuJoCo env on the same states |
| `check_asset.py` | workstation: names, mass, FK, standing, env steps/s |

## MuJoCo → Isaac Lab mapping
| MuJoCo (`sim/mujoco/tracking_env.py`) | Isaac Lab (`sim/isaaclab/g1_tracking_env.py`) |
|---|---|
| `G1TrackingEnv(VecEnv)`, 32 envs on CPU | `DirectRLEnv`, 4096 envs on GPU, wrapped by `RslRlVecEnvWrapper` |
| `data.ctrl` position servos (kp 500) | `ImplicitActuatorCfg` with the MJCF gains, `actuators.target_command.set_position_index` |
| `xfrc_applied[pelvis]` root wrench | `permanent_wrench_composer.set_forces_and_torques_index(is_global=True)` |
| `data.xpos / xmat` of `PAIRS` bodies | `body_link_pos_w / body_link_quat_w` (xyzw → matrix), minus `env_origins` |
| `reset_idx` + RSI from `ik.npz` | `_reset_idx` + same npz (MuJoCo wxyz → xyzw, local → world angular velocity) |
| `set_params`, `refresh_ik`, `take_batch` (S3) | same methods (reference and start poses re-uploaded to the GPU) |

Joint order inside the env is MuJoCo's, so checkpoints move between the two backends unchanged.

## Run
```bash
python -m Reactor.sim.isaaclab.check_asset --envs 1024
python -m Reactor.train --sim isaaclab --envs 4096 --steps 24 --clips 07_01 02_01 05_02 05_06 60_01 --iters 20000 --run is_s2
```
Add `--ttsa --eta 1e-4` for S3. Evaluate any checkpoint on the Mac with `-m Reactor.sim.mujoco.eval_tracking`.
