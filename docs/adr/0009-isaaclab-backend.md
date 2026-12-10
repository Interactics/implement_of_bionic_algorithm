# ADR 0009 · Isaac Lab backend for the RTX 5090 workstation

**Status:** accepted (2026-12-10, user: "이제 만들어줘"), code written; amended below after reading the Isaac Lab 3.0 source

## Context
On the M1, MuJoCo runs 32 envs on the CPU at about 1,400 samples/s. S2b/S3 show the policy is far from converged
(about 9 M samples vs the paper's about 2 B), and checkpoints swing by 2× in body error. The paper's budget needs a GPU
simulator: Isaac Lab on the RTX 5090 workstation (estimate 50–100 k samples/s with 4096 envs → 6–11 h for 2 B).

Constraints:
- The workstation uses a **venv** (no conda access there; user, 2026-12-10). Isaac Lab supports pip/uv installs.
- The RTX 5090 (Blackwell, SM 12.0) needs Isaac Sim 5.1 or later. **Workstation: Isaac Sim 6.2.0** (user, 2026-12-10)
  → Isaac Lab **3.0.0** (Isaac Sim 6.2 is the bug-fix release for Isaac Lab 3.0 GA), **Python 3.12** in the venv.
  Write the env against the Isaac Lab 3.0 API.
- ADR 0006 rule 1: `core/` stays simulator-free, so reward, reference $g(p)$, metrics and the TTSA gradient
  (`core/upper.py`) move unchanged. ADR 0006 rule 2: `sim/isaaclab/` is created when the workstation work starts (now).
- The Mac cannot run Isaac Lab; only the env's math can be checked here (with Isaac Lab stubbed out).

## Decision
```
Reactor/sim/isaaclab/
├── README.md            install (venv/uv), version pairing, run commands, MuJoCo → Isaac Lab mapping
├── g1_tracking_env.py   DirectRLEnv port of sim/mujoco/tracking_env.py (same obs 391, action 35, Tab. 1 reward)
└── assets.py            G1 articulation config + PAIRS mapped to the USD body names
```
- **Same interfaces, new backend.** The env exposes the same pieces S3 uses: `set_params(p)`, `take_batch()`
  (batch $\mathcal D$ on GPU), `reset_idx` with adaptive clip sampling and RSI. `Reactor/train.py` gets
  `--sim mujoco|isaaclab`; PPO config (Tab. 2) and the TTSA callback stay as they are.
- **RSI start poses come from the MuJoCo IK** (`outputs/s1b_ik/<clip>/ik.npz`, and re-solved on CPU when $p$ moves).
  `mujoco` is a pip package on Linux too, so the IK keeps one implementation; the env only maps joint order.
- **Root wrench** → `set_external_force_and_torque` on the pelvis body (same deadband/scales as ADR 0007).
- **Physics backend:** Isaac Lab 3.0 defaults to **Newton with MJWarp** (MuJoCo on the GPU), OV PhysX is optional.
  Newton/MJWarp is the natural choice: same contact model family as the Mac runs, so S2/S3 numbers stay comparable.
- **Task registration:** an external project made with `isaaclab --new` (`direct:single-agent`), registered via the
  `isaaclab.tasks` entry-point group. `Reactor/train.py --sim isaaclab` builds the env from that task so the TTSA
  callback keeps working (Isaac Lab's own `isaaclab train` CLI has no hook for it).
- **Scale:** 4096 envs × 24 steps (≈ 98 k samples/iteration, paper Tab. 2). The upper level then gets 30× more samples
  per gradient, the main fix for the noisy $p$ seen in S3 v1.
- **Check before trusting numbers:** the G1 in Isaac Lab's asset library may differ from the Menagerie MJCF
  (joint count, limits, actuator gains). First step on the workstation: compare masses, joint limits and the S0
  standing test against MuJoCo, and log the differences in the devlog.

## Consequences
- Training code and `core/` are shared, so MuJoCo results (S2b, S3) and Isaac Lab results stay comparable.
- Two G1 models (MJCF, USD) must be kept in sync by name; `assets.py` asserts every name in `PAIRS` exists.
- The workstation needs: the clip npz files from `outputs/s1b_ik/`, the dataset, and `requirements-isaaclab.txt`.

## Amendment (2026-12-10): what was built, after reading the Isaac Lab 3.0.0 source
```
Reactor/sim/isaaclab/
├── assets.py            G1 spawned from OUR MJCF (sim_utils.MjcfFileCfg on Reactor/robots/g1/g1.xml), PD gains from it
├── g1_tracking_env.py   G1TrackingEnv(DirectRLEnv) + G1TrackingEnvCfg (Newton/MJWarp) + make_env()
├── check_port.py        Mac: env math vs MuJoCo env on the same states (isaaclab stubbed) -> passes, obs diff 1.6e-7
├── check_asset.py       workstation: names, mass, FK, standing, env steps/s (Isaac vs MuJoCo)
├── README.md, WORKSTATION.md
```
Changes to the proposal:
- **Robot asset: our MJCF, not Isaac Lab's `G1_CFG`.** `G1_CFG` is the older 37-DoF G1 with hands; ours is Menagerie's
  29-DoF rev 1.0. Isaac Lab 3.0 can spawn an MJCF directly (`MjcfFileCfg`, kitless via the standalone importer), so
  bodies, joints and masses stay identical. Actuators: one `ImplicitActuatorCfg` with the MJCF values (kp 500, kd from
  dampratio 1, effort limits, armature 0.01). Joint `frictionloss 0.3` is not set (Isaac Lab friction is a different
  quantity); check_asset.py shows whether that matters.
- **Everything inside the env in MuJoCo joint order and MuJoCo frames.** Isaac Lab 3.0 quaternions are **xyzw**; the env
  converts them to rotation matrices once. Joints are permuted with `find_joints(names, preserve_order=True)`.
  Benefit: an Isaac-trained checkpoint runs unchanged in `sim/mujoco/eval_tracking.py` (sim-to-sim check on the Mac).
- **Root wrench:** `robot.permanent_wrench_composer.set_forces_and_torques_index(..., is_global=True)` on the pelvis
  (Isaac Lab 3.0 API; `set_external_force_and_torque` no longer exists). Joint targets:
  `robot.actuators.target_command.set_position_index`. State writes: `write_root_link_pose/velocity_to_sim_index`,
  `write_joint_state_to_sim_index`.
- **No task registration.** `train.py --sim isaaclab` builds the env directly inside `isaaclab.app.launch_simulation`
  and wraps it with `isaaclab_rl.rsl_rl.RslRlVecEnvWrapper`; the same `OnPolicyRunner` + TTSA callback run on top.
  The `isaaclab --new` external-project route is only needed to use Isaac Lab's own `isaaclab train` CLI.
- **Timing:** sim dt 5 ms × decimation 4 = 20 ms control (as on the Mac), MJWarp 2 substeps (2.5 ms vs the Mac's 2 ms),
  implicitfast. Contact budgets `njmax=300, nconmax=80` per env are a first guess (raise if MJWarp warns).
- **S3 batch cap:** with 4096 envs, $|\mathcal D|$ is ≈ 98 k per iteration; `take_batch` subsamples 16,384 at random
  (the gradient is a mean, so this stays unbiased) to keep the CPU autograd step short.
