# AMP architecture

Block model of the AMP baseline (AMP ADR 0001). **Update this file whenever a block, interface or flow changes**;
devlogs name the blocks they touch (A0…A7). ReActor's architecture is in the root `docs/architecture.md`; the
two are separate on purpose.

## 1. Block diagram

```mermaid
flowchart LR
    subgraph Pinned["A0 AMP/third_party (pinned copies + SHA-256)"]
        MJ[("G1 MJCF + meshes")]
        MET["reactor/metrics.py<br/>reactor/probe.py"]
    end
    IKR[("Reactor/outputs/s1b_ik/&lt;clip&gt;/ik.npz<br/>read once")]
    subgraph Data["A1 data/export.py (CPU)"]
        FR[("outputs/motions/raw<br/>frozen copies")]
        EX["resample 50 Hz, FD velocities,<br/>FK, features"]
        ML[("outputs/motions/walk.npz")]
    end
    subgraph Core["A2 core/ (torch, no simulator)"]
        FEAT["features.py"]
        MLIB["motion_lib.py"]
        DISC["discriminator.py"]
        RB["replay.py"]
        RW["reward.py"]
    end
    subgraph Sim["A3 sim/isaaclab (GPU)"]
        G1["g1.py"]
        ENV["g1_amp_env.py"]
    end
    WR["A4 amp_wrapper.py"]
    TR["A5 train.py<br/>OnPolicyRunner + D callback"]
    EV["A6 eval.py<br/>rollout / score"]
    TS["A7 tests/test_cpu.py"]

    IKR --> FR --> EX --> ML
    MJ --> EX
    FEAT --> EX
    MJ --> G1 --> ENV
    ML --> MLIB --> ENV
    FEAT --> ENV
    RW --> ENV
    ENV -->|"obs, r_g, amp_obs"| WR
    DISC --> WR
    WR --> RB
    WR -->|"obs, r"| TR
    MLIB --> TR
    RB --> TR
    TR -->|"update D"| DISC
    TR -->|"model_N.pt, disc_N.pt"| EV
    MET --> EV
    ROLL[("ReActor rollout files<br/>read only")] --> EV
```

| Block | File | Runs on | Status |
|---|---|---|---|
| A0 Pinned shared parts | `third_party/pin.py`, `MANIFEST.json` | CPU | done, tested |
| A1 Motion export | `data/export.py` | CPU (MuJoCo) | done, tested |
| A2 Core | `core/{features,motion_lib,discriminator,replay,reward}.py` | CPU/GPU | done, tested; task form, style coef, GP form, D activation and weight decay, RSI prob are options |
| A3 Env | `sim/isaaclab/{g1,g1_amp_env,convert_usd}.py` | GPU (Isaac Lab 3.0) | smoke test passed (64 envs, 20 it) |
| A4 Reward wrapper | `amp_wrapper.py` | CPU/GPU | done, tested with a fake env |
| A5 Trainer | `train.py` | GPU | pilot 1 ran (2000 it); options for the authors'-code settings (task form, style coef, D weight decay, GP form, D steps, RSI prob; defaults = pilot 1), writes `args.json` |
| A6 Eval | `eval.py` | score: CPU; rollout: GPU | score tested; rollout **never run** |
| A7 Tests | `tests/test_cpu.py` | CPU | 19 tests pass |

## 2. Interfaces

| Interface | Where | Shape / content | Units / frame |
|---|---|---|---|
| IK clip (input) | `outputs/motions/raw/<clip>.npz` | `qpos` (T, 36) = root pos, quat **wxyz**, 29 joints; `fps` | m, rad; world z-up; MuJoCo joint order; 120 Hz |
| Motion file | `outputs/motions/walk.npz` | `qpos` (F, 36), `qvel` (F, 35) = v world, ω **world**, q̇; `ee` (F, 4, 3); `feat` (F, 80); `clip_start`, `clip_len`, `joint_names`, `ee_names`, `raw_sha256`, `dt` | 50 Hz |
| State features $s$ | `core/features.py` | 80 = q 29, q̇ 29, $v_b$ 3, $\omega_b$ 3, hands/feet rel. base 12, height 1, $g_b$ 3 | base frame; quaternion helpers (xyzw↔wxyz, product) live here too, tested against MuJoCo |
| `amp_obs` | env `extras` | (N, 160) = $(s, s')$, $s'$ before reset | — |
| Policy obs | env `"policy"` | (N, 96) = $\omega_b$, $g_b$, command, $q - q_\text{stand}$, $\dot q$, last action | — |
| Action | env | (N, 29), $q^* = q_\text{stand} + 0.5a$, clipped to ±5 and the MJCF ctrl range | rad |
| Rollout | `outputs/eval/<run>/rollouts/<k>.npz` | `qpos` (T, 36), `dt`, `fell`, `cmd`, `v_b`, `w_b`, `tau`, `qd` | same as ReActor rollouts |
| Shared metrics | `eval.py score` | ground/self penetration, sliding, floating, contact frac (+ AMP-only err_v_xy, err_w_z, cot) | cm, cm/s |

## 3. One training iteration (sequence)

```mermaid
sequenceDiagram
    participant R as OnPolicyRunner (PPO)
    participant W as AmpVecEnv (wrapper)
    participant E as G1AmpEnv (Isaac Lab)
    participant D as Discriminator
    participant B as Replay buffer
    participant M as MotionLib
    loop 24 steps
        R->>W: step(a)
        W->>E: step(a)
        E->>E: physics x4, s' = features (before reset)
        E->>E: r_g, dones, reset (RSI from M), s = features
        E-->>W: obs, r_g, dones, amp_obs = (s, s')
        W->>D: r_s = max[0, 1 - 0.25 (D - 1)^2]
        W->>B: insert (s, s')
        W-->>R: obs, r = 0.35 r_g + 0.65 r_s
    end
    R->>R: PPO update (5 epochs x 4 mini-batches)
    R->>D: iteration callback
    loop 2 epochs x 4 mini-batches
        D->>M: reference pairs
        D->>B: policy pairs
        D->>D: LSGAN loss + gradient penalty, Adam step
    end
    D-->>R: AMP/* scalars, disc.csv, disc_N.pt
```
