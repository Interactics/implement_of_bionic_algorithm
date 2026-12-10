# ADR 0009 · Isaac Lab backend for the RTX 5090 workstation

**Status:** proposed (2026-12-10), waiting for the user's go

## Context
On the M1, MuJoCo runs 32 envs on the CPU at about 1,400 samples/s. S2b/S3 show the policy is far from converged
(about 9 M samples vs the paper's about 2 B), and checkpoints swing by 2× in body error. The paper's budget needs a GPU
simulator: Isaac Lab on the RTX 5090 workstation (estimate 50–100 k samples/s with 4096 envs → 6–11 h for 2 B).

Constraints:
- The workstation uses a **venv** (no conda access there; user, 2026-12-10). Isaac Lab supports pip/uv installs.
- The RTX 5090 (Blackwell, SM 12.0) needs Isaac Sim 5.1 or later; Isaac Sim 4.5 does not run on it. The current Isaac
  Lab line is 3.0 (beta) on Isaac Sim 6.x. Exact pairing: check the workstation's install before writing code.
- ADR 0006 rule 1: `core/` stays simulator-free, so reward, reference $g(p)$, metrics and the TTSA gradient
  (`core/upper.py`) move unchanged. ADR 0006 rule 2: `sim/isaaclab/` is created when the workstation work starts (now).
- The Mac cannot run Isaac Lab, so nothing in `sim/isaaclab/` can be tested here.

## Decision (proposed)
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
- **Scale:** 4096 envs × 24 steps (≈ 98 k samples/iteration, paper Tab. 2). The upper level then gets 30× more samples
  per gradient, the main fix for the noisy $p$ seen in S3 v1.
- **Check before trusting numbers:** the G1 in Isaac Lab's asset library may differ from the Menagerie MJCF
  (joint count, limits, actuator gains). First step on the workstation: compare masses, joint limits and the S0
  standing test against MuJoCo, and log the differences in the devlog.

## Consequences
- Training code and `core/` are shared, so MuJoCo results (S2b, S3) and Isaac Lab results stay comparable.
- Two G1 models (MJCF, USD) must be kept in sync by name; `assets.py` asserts every name in `PAIRS` exists.
- The workstation needs: the clip npz files from `outputs/s1b_ik/`, the dataset, and `requirements-isaaclab.txt`.
