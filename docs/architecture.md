# Architecture

> Software view (scripts, data flow). For the **control / RL view** (loops, signals, rates, equations) see [control-architecture.md](control-architecture.md).

System model of the ReActor reimplementation. Diagrams are Mermaid (they render on GitHub). **Update this file whenever a block, interface or flow changes**; devlogs name the blocks they touch by ID (B1…B8).

> **Location (2026-12-09, ADR 0006):** blocks B1–B8 are the phase-1 baseline and live in `BasicRetargeting/`; the `scripts/`, `assets/`, `outputs/` paths below are relative to that folder. `dataset/` stays at the workspace root (shared). The mini ReActor on Unitree G1 will go to `Reactor/`.

## 1. Block diagram

```mermaid
flowchart LR
    subgraph Data
        B1["B1 Dataset extraction<br/>extract_amass_clips.py"]
        B2["B2 SMPL forward kinematics<br/>amass.py"]
    end
    subgraph Retargeting
        B3["B3 Kinematic retargeting (IK)<br/>retarget.py"]
    end
    subgraph RL["RL tracking (ReActor lower level)"]
        B4["B4 Tracking env<br/>tracking_env.py"]
        B5["B5 PPO trainer<br/>train_tracking.py"]
    end
    B6["B6 Robot model<br/>assets/humanoid.xml"]
    B7["B7 Visualization<br/>spawn_humanoid / play_amass / --view / --play"]
    B8["B8 Evaluation<br/>metrics.py, eval_policy.py"]

    AR[("AMASS CMU archive")] --> B1 -->|clip .npz| B2
    B2 -->|joints T×22×3| B3
    B6 --> B3
    B3 -->|reference qpos T×28| B4
    B6 --> B4
    B4 <-->|obs 228 / action 27 / reward| B5
    B5 -->|checkpoints| B7
    B3 -->|reference qpos| B7
    B2 -->|joints| B7
    B3 -->|IK qpos| B8
    B5 -->|policy rollouts| B8
    B8 -.->|"bilevel update of p (planned)"| B3
```

| Block | Implemented in | Input | Output | Status |
|---|---|---|---|---|
| B1 Dataset extraction | `scripts/extract_amass_clips.py` | `dataset/CMU.tar.bz2` | `dataset/CMU/<subj>/<clip>.npz` | done |
| B2 SMPL forward kinematics | `scripts/amass.py` | clip `.npz` (+ optional `dataset/smpl/*/model.npz`) | joint positions (T, 22, 3), fps | done (approx. skeleton, ADR 0002) |
| B3 Kinematic retargeting | `scripts/retarget.py` | joints, robot model | `outputs/retarget/<clip>.npz` (qpos), `.png` | done |
| B4 Tracking env | `scripts/tracking_env.py` | reference qpos, robot model, action | obs, reward, done | done (ADR 0004) |
| B5 PPO trainer | `scripts/train_tracking.py` | B4 (8 parallel envs) | `outputs/tracking/<run>/model_*.zip`, `progress.csv` | done |
| B6 Robot model | `assets/humanoid.xml` | — | MJCF, 21 actuated hinges + free root | done |
| B7 Visualization | `spawn_humanoid.py`, `play_amass.py`, `retarget.py --view`, `train_tracking.py --play` | any of the above | viewer / PNG | done |
| B8 Evaluation | `metrics.py`, `eval_policy.py` | B3 qpos (+ source clip for contacts), B5 best policy | falls, body error, helper force; ground/self penetration, foot sliding, foot floating (IK vs RL) | done |

## 2. Interfaces (data contracts)

| Interface | File / object | Shape | Units / frame | Producer → consumer |
|---|---|---|---|---|
| AMASS clip | `dataset/CMU/.../*_poses.npz` | `poses` T×156, `trans` T×3, `betas` 16, `gender`, `mocap_framerate` | axis-angle rad; m; z-up; 120 fps | B1 → B2 |
| Source joints | `np.ndarray` | T×22×3 | m, world z-up, SMPL joint order (`amass.NAMES`) | B2 → B3, B7 |
| Keypoint map | `retarget.KP` | 17 entries (body, offset, SMPL ids, parent, weight) | m, body frame | B3 internal |
| Reference motion | `outputs/retarget/<clip>.npz` | `qpos` T×28, `fps` | root pos m + quat (w,x,y,z), 21 hinge angles rad; 120 fps | B3 → B4, B7 |
| Observation | `TrackingEnv._obs()` | 228 | m, rad, m/s, rad/s; heading frame for positions | B4 → B5 |
| Action | policy output | 27 = 21 joints + 6 wrench | [−1, 1] → ±0.5 rad residual setpoints; ±400 N, ±100 Nm (deadband 0.1) | B5 → B4 |
| Reward | `TrackingEnv._reward()` | scalar (+ `last_terms` dict) | weights of paper Tab. 1 | B4 → B5 |
| Checkpoint | `outputs/tracking/<clip>_<t0>-<t1>/model_<n>_steps.zip` + `model_vecnormalize_<n>_steps.pkl` | — | SB3 PPO + obs/reward normalization | B5 → B7 |

## 3. One RL episode (B4 ↔ B5)

```mermaid
sequenceDiagram
    participant P as PPO policy (B5)
    participant E as TrackingEnv (B4)
    participant S as MuJoCo physics
    P->>E: reset()
    E->>S: RSI: set qpos/qvel to reference frame f (random) + noise
    E-->>P: obs₀
    loop every 20 ms (50 Hz) until done
        P->>E: action (21 residual setpoints + 6 wrench)
        E->>S: 4 × [PD torque = kp(q_ref+0.5a − q) − kd·q̇, clip to motor limit] + root wrench
        S-->>E: new state
        E->>E: reward = Σ tracking terms + 20 survival − regularization (Tab. 1)
        alt torso error > 0.5 m or > 1 rad
            E-->>P: obs, reward 0, terminated
        else reached end of clip
            E-->>P: obs, reward, truncated
        else
            E-->>P: obs, reward
        end
    end
```

```mermaid
stateDiagram-v2
    [*] --> Reset
    Reset --> Tracking: RSI at random reference frame
    Tracking --> Tracking: step (reward)
    Tracking --> Terminated: torso pos err > 0.5 m / ori err > 1 rad
    Tracking --> Truncated: end of reference clip
    Terminated --> Reset
    Truncated --> Reset
```

## 4. Phase 2: mini ReActor (`Reactor/`, ADR 0006)

```mermaid
flowchart LR
    D[("dataset/ AMASS CMU")] --> C1["C1 Source motion<br/>core/motion.py<br/>x, R, v, w (T×22)"]
    C1 --> C2["C2 Reference mapping g = f(m, p)<br/>core/reference.py (eqs. 8–14)"]
    R1["R1 Robot model + config<br/>robots/g1 (29 DoF), config.py (14 pairs, T-pose)"] --> R2["R2 MuJoCo backend<br/>sim/mujoco/g1.py, spawn_g1.py, show_reference.py"]
    R2 -->|"nominal frames xt, Rt (14)"| C2
    C2 -->|"g_t: x, R, v, w (T×14)"| R2
    C2 -->|g_t| IK["R3 IK baseline<br/>sim/mujoco/ik.py, kinematic_baseline.py"]
    R1 --> IK
    IK -->|"qpos_t, contacts, foot gap/xy"| C3["C3 Metrics (Tab. 3)<br/>core/metrics.py"]
    C1 -->|"source feet → reference contact"| C3
    IK -->|"qpos_t, qvel_t = start states (RSI)"| ENV["R4 Tracking env (rsl_rl VecEnv)<br/>sim/mujoco/tracking_env.py"]
    C2 -->|g_t| ENV
    C4["C4 Reward (Tab. 1)<br/>core/reward.py"] --> ENV
    ENV -->|"batch D: sim frames s_t"| C5["C5 Upper level TTSA (eqs. 6-7)<br/>core/upper.py + train.py --ttsa"]
    C5 -->|"p (set_params)"| ENV
    C4 --> ENVI["R5 Tracking env, Isaac Lab 3.0 (GPU, 4096 envs)<br/>sim/isaaclab/g1_tracking_env.py<br/>--init rsi | paper (psi, ADR 0010)<br/>clips + blow-up reset (ADR 0011)"]
    C2 -->|g_t| ENVI
    C5 -->|"p (set_params)"| ENVI
    ENVI -->|"batch D (psi = 1)"| C5
    ENVI <-->|"obs, reward / action"| PPO
    PPO -->|"checkpoint (+ p)"| PLAY["R6 Isaac replay + videos<br/>sim/isaaclab/play.py (--human, --keep-going, --log, --start)"]
    C1 -->|"source joints (human capsules)"| PLAY
    PPO -->|checkpoints| CKV["R7 Progress videos + metrics<br/>sim/mujoco/ckpt_videos.py (MuJoCo, --isaac)"]
    C1 --> VIZ["R8 Source / reference videos<br/>sim/mujoco/render_reference.py, sim/isaaclab/show_amass.py"]
    C2 --> VIZ
    ENV <-->|"obs, reward / action"| PPO["PPO (rsl_rl)<br/>Reactor/train.py"]
    PPO -->|policy| EV["Eval from frame 0<br/>eval_tracking.py"]
    EV --> C3
```

| Block | Implemented in | Input | Output | Status |
|---|---|---|---|---|
| C1 Source motion | `Reactor/core/motion.py` | clip `.npz` | body frames + velocities (T,22,·) | done (approx. skeleton, ADR 0002) |
| C2 Reference mapping | `Reactor/core/reference.py` | C1, nominal frames, p | $g_t$ (T,14,·), $s$, $z_\text{nom}(p)$ (lowest foot target on the floor for any p, ADR 0011) | done (S1a) |
| C3 Metrics | `Reactor/core/metrics.py` | per-frame depths, foot xy/gap, contact (ankle or toe; strict = flat foot, ADR 0012) | Tab. 3 numbers, sliding/floating for both contact definitions | done (S1b; strict contact 2026-12-14) |
| R3 IK baseline | `Reactor/sim/mujoco/ik.py`, `kinematic_baseline.py` | $g_t$, R1 | `Reactor/outputs/s1b_ik/<clip>/` (ik.npz, overlay.gif, robot.gif) | done (S1b) |
| C4 Reward | `Reactor/core/reward.py` | sim and reference frames, torques, actions, wrench (torch, batched) | Tab. 1 terms | done (S2) |
| Port checks | `Reactor/sim/isaaclab/check_port.py` (env math, no simulator), `check_asset.py` (names, mass, FK, standing), `check_dynamics.py` (same actions through Isaac and MuJoCo) | G1 MJCF, converted USD | printed comparison Isaac vs MuJoCo | done (2026-12-14: equal except torque-saturated joints) |
| Robot selection, ANYmal C (ADR 0013) | `Reactor/robots/active.py` (`REACTOR_ROBOT=g1\|anymal_c`), `Reactor/robots/anymal_c/` (Menagerie MJCF, `config.py`: 9 pairs, upright nominal, virtual T-pose front legs, foot point), `assets.anymal_c_cfg()`, `convert_usd.py anymal_c`, `check_anymal.py` | active robot config | PAIRS, FEET, nominal pose, mass, paths for IK, env and evaluation | done 2026-12-15; runs `is_{lower,bilevel}_anymal_seed{1,2}` |
| S4 Evaluation | `Reactor/sim/mujoco/s4_compare.py`, `eval_tracking.py` (MuJoCo replay); `Reactor/sim/mujoco/s4_isaac.py` (Isaac rollouts from `play.py --full --log`) | checkpoints (+ `p.npz`), IK npz / Isaac rollout npz | `Reactor/outputs/s4/<name>/{table.md, results.csv, s4.png}`; since ADR 0012 also body error vs $g(p)$, upper loss $\mathcal L$, IK resampled to 50 Hz | done (Isaac table 2026-12-11, ADR 0012 columns 2026-12-14) |
| R5 Tracking env (Isaac Lab) | `Reactor/sim/isaaclab/{assets,g1_tracking_env,check_port,check_asset,convert_usd}.py`, `train.py --sim isaaclab [--init paper] [--grounded-start] [--seed N] [--save-every N] [--resume ckpt [--params p.npz]]` | same as R4, G1 from `g1.xml` (USD converted once by `convert_usd.py`) | same as R4 (checkpoints interchangeable); `/track/blowups` | done on the workstation (ADR 0009, 0010): seed study `is_{s2,s3}_paper_seed1–5` evaluated; ADR 0011 fixes (action/obs clip, fail on non-finite or runaway velocities, $z_\text{nom}(p)$) → retraining `is_{s2,s3}_fix_seed1–5` running since 2026-12-12 |
| R6 Isaac replay | `Reactor/sim/isaaclab/play.py` | checkpoint (+ `p_*.npz`), clip, start frame | MP4 (Newton GL, headless), optional source human, per-step wrench/ψ/height log `.npz` | done |
| R7 Progress videos | `Reactor/sim/mujoco/ckpt_videos.py` | run folder (checkpoints every N it) | `videos/<it>/<clip>.mp4`, `videos/metrics.csv` (MuJoCo replay), `--isaac` → R6 | done |
| R8 Source / reference videos | `Reactor/sim/mujoco/render_reference.py`, `Reactor/sim/isaaclab/show_amass.py` | C1, C2, IK npz | `outputs/s1a_reference/<clip>/{reference,source_isaac}.mp4` | done |
| C5 Upper level | `Reactor/core/upper.py`, `Reactor/train.py --ttsa` | batch $\mathcal D$ (source frames, sim frames), $p$ | new $p$ ($p_z \ge 0$ since ADR 0011; warm start `--warmstart 1000` and world-frame common-mode removal `core/reference.remove_common` since ADR 0012), `p_<it>.npz`, `p_latest.npz`, `Upper/*` logs (`--upper-log`: loss only, lower-level runs) | done (S3 v3, ADR 0012) |
| R4 Tracking env | `Reactor/sim/mujoco/tracking_env.py`, `Reactor/train.py`, `eval_tracking.py` | $g_t$, IK start states, C4 | policy checkpoints, `Reactor/outputs/s2_tracking/<run>/` | done (S2, 07_01); holds the ADR 0011 constants `ACT_CLIP`, `OBS_CLIP`, `RUNAWAY` shared with R5 |
| R1 Robot model | `Reactor/robots/g1/` | — | MJCF + 35 meshes, pairs, T-pose | done |
| R2 MuJoCo backend | `Reactor/sim/mujoco/` | R1, C2 | nominal frames, renders | spawn + reference render |
