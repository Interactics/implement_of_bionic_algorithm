# AMP_hw ADR 0001 · Port of the authors' AMP for Hardware to our Isaac Lab setup

**Status:** Accepted for option G1 (2026-12-16). The port itself was approved by the user (2026-12-16 20:34 Berlin): "그래? 그러면
일단 우리가 만든 AMP 돌려보고, 돌리는 과정에 AMP for Hardware를 포팅하는거야 어때."
- Scope **option G1**, as relayed by the coordinating session, which quotes the user's 20:37 message: "G1 으로 하자.
  근데 개 모션은 애니말로 해도 되는거 아니야?". It first arrived through the relay; the user's own message (sent 19:37:48 UTC) reached me later and confirms it. Earlier the user asked
  "그러면 AMP for Hardware랑 둘다 돌릴 수 있나?", so both versions are to be run.
- The GPU runs follow `pilot2_code`, one job at a time.
- The A1 reproduction is kept below as "later, not decided".

## Big picture
We have our own AMP (`AMP/`). Its paper audit found no bug, but our training does not hold the style reward (pilot 1).
The authors' code (`escontra/AMP_for_hardware`, BSD-3, Isaac Gym, rsl_rl 1.0.2 fork) is public. Isaac Gym cannot run
here (Python ≤ 3.8, no PyTorch build for the RTX 5090), so we port it to our stack: Isaac Lab 3.0, Newton/MJWarp,
torch 2.11, Python 3.12.

The port answers two questions:
1. **Is our AMP implementation equivalent to the authors'?** Compare their algorithm and ours on the identical
   env and data.
2. **Does AMP work in our physics stack at all?** Reproduce the paper on its own robot (A1) and data (dog mocap).

```mermaid
flowchart LR
  subgraph TP["AMP_hw/third_party (git-ignored clone, commit bfb0dbd)"]
    UP["AMP_for_hardware<br/>rsl_rl 1.0.2 fork, legged_gym, A1 URDF, dog mocap, A1 checkpoint"]
  end
  UP -- "vendor.py: copy + import rename only" --> V["AMP_hw/amp_rsl_rl<br/>AMPPPO, AMPDiscriminator, ReplayBuffer,<br/>Normalizer, ActorCritic (verbatim)"]
  subgraph G1opt["Option G1"]
    AD["G1 adapter<br/>their VecEnv API"] --> ENVG["AMP/sim/isaaclab/g1_amp_env.py<br/>(read-only import)"]
    MLG["motion adapter<br/>AMP/outputs/motions/walk.npz"]
    RUN["runner (rewritten from AMPOnPolicyRunner)"]
  end
  subgraph A1opt["Option A1"]
    ENVA["A1 AMP env (new, Isaac Lab DirectRLEnv)<br/>30 Hz, their rewards/obs/DR/commands"]
    USD["A1 URDF -> USD (Kit, once)"]
    MOC["their AMPLoader + dog mocap"]
  end
  V --> RUN
  RUN --> AD
  RUN --> MLG
  RUN --> ENVA
  USD --> ENVA
  MOC --> RUN
  OURS["our AMP (AMP/)"] -. "same env, same data: compare" .-> ENVG
  OURS -. "optional" .-> ENVA
```

## Options
| | **G1**: their algorithm on our G1 env | **A1**: their env and robot, re-created in Isaac Lab |
|---|---|---|
| Question answered | 1 (our implementation vs theirs, identical robot, env, data) | 2 (does the paper reproduce in our stack); then 1 again on A1 |
| Verbatim | `amp_rsl_rl`: AMPPPO, AMPDiscriminator, ReplayBuffer, Normalizer, ActorCritic, RolloutStorage | the same, plus `AMPLoader` with their mocap and the A1 URDF |
| Rewritten | a thin adapter to their VecEnv API (`step` → obs, privileged obs, reward, dones, extras, reset ids, terminal AMP states; `get_amp_observations`); a motion adapter that serves our `walk.npz` pairs as `feed_forward_generator`; the runner loop (theirs imports `AMPLoader` → `pybullet_utils`, A1 specific) | as G1, plus a full Isaac Lab env from `legged_robot.py` / `a1_amp_config.py`: 30 Hz (0.005 × 6), P control kp 80 kd 1, scale 0.25, tracking rewards ×dt, obs 42/48 with noise, DR (friction 0.25–1.75, mass ±1 kg, pushes 1 m/s / 15 s, gains ×0.9–1.1), commands, RSI from mocap, AMP observation (q, feet in base frame, v, ω, q̇, z) |
| Cannot match | physics engine (Isaac Gym PhysX → Newton/MJWarp); torch 1.x → 2.11 numerics; G1 is not their robot | the same; A1 contact and actuator behaviour differ; their analytic A1 foot FK vs sim body positions |
| New downloads | none | none for the robot (URDF and meshes are in the clone); `pybullet` pip package for `AMPLoader` (asked separately) or a small rewrite of its quaternion helpers |
| Effort | ~0.5–1 day | ~2–3 days more (env, asset conversion, DR, debugging) |
| Risks | the adapter decides the frame and termination handling, and a mistake there looks like an algorithm difference | the env port is large; a wrong obs layout or scale silently breaks it. Mitigated by their released checkpoint (`logs/a1_amp_example/.../model_36450.pt`): it must walk in our A1 env before we train |
| Success | their AMPPPO trains on the G1 env without errors; their and our AMP with matched settings give similar curves ($r_s$, D outputs, $r_g$, falls) over 2 seeds; differences are explained by the known algorithm differences (below) | (i) their checkpoint walks in our A1 env at the commanded speeds; (ii) training from scratch reaches a pace or trot similar to the mocap with velocity error < 0.2 m/s; (iii) our AMP on the same env gives similar results |

**Known differences between their algorithm and ours** (from the code; the cross-check tests document each one):
1. One Adam for policy and D with an adaptive LR; ours uses a separate Adam at 1e-4.
2. The gradient penalty is evaluated on the **raw** expert batch, while the loss and the reward use normalized
   inputs (`amp_ppo.py:235`). Ours uses the normalized inputs.
3. The normalizer is updated with **already-normalized** states (`amp_ppo.py:222-227, 254-256`), so its statistics
   drift (test: true mean 3 → 1.23 after 50 updates). Ours is updated with the raw transitions.
4. The normalizer works per state (clip ±10); ours works per transition (no clip).
5. D uses ReLU; ours uses ELU by default.
6. D steps run interleaved with the PPO mini-batches; ours run after PPO.

In the port, 1–6 stay as the authors wrote them, because the port is "their algorithm". That includes the two quirks
of the reference implementation: the GP on the un-normalized input (2) and the normalizer updated with
already-normalized values (3). Our AMP deliberately does not copy them. If `hw_g1_seed1` and `pilot2_code` differ,
the first suspects are these two quirks, the shared optimizer with adaptive LR (1), and the 0.7 / 0.3 vs 0.65 / 0.35 mix. These differences are the
only things that should separate the two G1 runs.

**rsl_rl versions:** their fork (1.0.2) is vendored as `AMP_hw.amp_rsl_rl` by `AMP_hw/vendor.py`. The only edits
are 21 import lines (`rsl_rl.` → `AMP_hw.amp_rsl_rl.`, listed in `amp_rsl_rl/VENDOR_DIFF.txt`). The installed rsl_rl
6.1.0 is not touched, and nothing is pip-installed.

## Recommendation
**The ladder: G1 first, A1 after.**
- G1 is cheap and needs no downloads. It answers the question that matters for the ReActor comparison: is the AMP
  baseline we report a faithful AMP?
- A1 is the stronger validation, but it is a new env and robot. Its value depends on what G1 shows: if their algorithm
  also fails on the G1, the cause is the task or data, and A1 tells us whether AMP works in our stack at all.

## Done (common to both options, no decision needed)
- Clone at commit `bfb0dbdcf32bdf83a916790bddf193fffc7e79b8` (2022-04-27) in `AMP_hw/third_party/AMP_for_hardware`.
  It is git-ignored: 58 MB, of which 36 MB is `.git`, 13 MB `logs/` (checkpoint), 8.8 MB meshes, 0.5 MB mocap.
- `AMP_hw/amp_rsl_rl/` (tracked, 22 files plus LICENSE, VENDOR.json and VENDOR_DIFF.txt) is created by
  `python -m AMP_hw.vendor`. `python -m AMP_hw.vendor --check` verifies it.
- `AMP_hw/tests/test_cpu.py`, 8 tests:
  - their GP, loss terms, AMP reward and lerp, replay wraparound and normalizer;
  - **their vs our D on identical weights and tensors**: losses (code form) and rewards agree to 1e-4 with identity
    normalization;
  - the GP-input difference (2) and the normalizer drift (3), measured.

## Option G1 as built (CPU), who decides what
The port is the authors' algorithm on our env. Algorithm-side settings follow the authors' code; env-side settings
follow our G1 env, so that the only differences from our AMP are on the algorithm side.

| Setting | Port follows | Value |
|---|---|---|
| Runner, PPO, D, replay, normalizer | **authors** (`amp_rsl_rl`, verbatim) | AMPOnPolicyRunner, AMPPPO, AMPDiscriminator, ReplayBuffer 1e6, Normalizer (per state, clip 10) |
| Optimizer | authors | one Adam for actor-critic and D, lr 1e-3 adaptive (KL 0.01); D weight decay 1e-3 trunk / 1e-1 head |
| D loss and updates | authors | $0.5(\text{MSE}_E+\text{MSE}_P)+10\,\text{GP}$ (GP on the raw expert batch); one D step per PPO mini-batch = 5 × 4 = 20 |
| D network | authors | [1024, 512] ReLU |
| Reward mix | authors | $0.7\cdot 2\,r_s + 0.3\,r_g$ |
| Policy | authors | ActorCritic [512, 256, 128] ELU, `init_noise_std` 1.0, entropy 0.01, γ 0.99, λ 0.95, clip 0.2, 24 steps, 5 epochs, 4 mini-batches, no obs normalization |
| min std clamp | authors, adapted | `min_normalized_std` × joint range. Theirs is per A1 joint (0.05 / 0.02 / 0.05); **ours is 0.05 for all 29 joints** (`--min-normalized-std`) |
| Action | **authors**, via the adapter | $q^*=q_{stand}+0.25\,a$, clip ±100. The adapter passes $a/2$ to our env (scale 0.5), so the start noise is 1.0 × 0.25 = 0.25 rad, as theirs. Our env clamps its input to ±5, so $\lvert a\rvert\le 10$ is applied. No change to AMP/ |
| Policy observation | authors' layout, our quantities | actor 93 = $g_b$, cmd × (2, 2, 0.25), $q-q_{stand}$, 0.05 $\dot q$, last $a$; critic 99 = 2 $v_b$, 0.25 $\omega_b$ + actor (**asymmetric, as theirs**); clip 100; no observation noise |
| Task reward | **authors' form**, computed by our env | cfg `task_reward_form="squared"`, σ 0.25: $1.5\,e^{-\lVert e_v\rVert^2/0.25}+0.5\,e^{-e_\omega^2/0.25}$ |
| Robot, physics, control | ours | G1 29 DoF, MJCF PD, Newton/MJWarp, 50 Hz |
| Commands | ours | $v_x$ (0, 1.2), $v_y$ ±0.3, $\omega_z$ ±1, resampled every 10 s |
| Start, termination | ours | RSI always (theirs is also always on), falls, 20 s episodes; `init_at_random_ep_len` as their train script |
| Domain randomization | ours | none |
| AMP features and data | ours | 80 features incl. hands and projected gravity; frozen IK walks `walk.npz`, served by `G1AMPLoader` |

How their unchanged runner gets our data: `AMP_hw/g1/runner.py` registers `G1AMPLoader` under the module name their
runner imports `AMPLoader` from, **before** the runner is imported. No line of their file changes, and
`pybullet_utils` is not needed.

Remaining differences to our `pilot2_code`, all on the algorithm side, which is the point of the comparison:
- shared vs separate optimizer (lr 1e-3 adaptive vs 1e-4);
- ReLU vs ELU;
- GP on the raw vs the normalized input;
- normalizer per state and updated with normalized states, vs per transition on raw data;
- mix 0.7 / 0.3 vs 0.65 / 0.35;
- D steps interleaved with PPO vs after it;
- the min std clamp;
- asymmetric critic;
- observation scales vs empirical normalization.

Files:
- `AMP_hw/g1/adapter.py` (`TheirG1Env`)
- `AMP_hw/g1/runner.py` (`G1AMPLoader`, `train_cfg`)
- `AMP_hw/train_g1.py`
- `AMP_hw/g1/eval_rollout.py`, which writes the same rollout format as `AMP/eval.py`
- `AMP_hw/tests/test_g1_adapter.py`, 5 tests, including their runner for 2 iterations on a fake env

The GPU smoke test and `hw_g1_seed1` wait for the user's confirmation of G1 and for `pilot2_code` to finish (one GPU
job at a time).

## Later, not decided: option A1
- Their released checkpoint `logs/a1_amp_example/Apr25_18-17-33_/model_36450.pt` would be the first check of an A1 port.
- **The mocap cannot go on another quadruped as is**, for example ANYmal. The files in `datasets/mocap_motions` are
  already retargeted to the A1. Each frame has 61 values: root pos 3, quat 4, 12 A1 joint angles, 12 toe positions,
  and velocities. FrameDuration is 0.021 s. Another robot would need re-retargeting from the raw dog keypoints,
  which are not in the repo. I checked `pace0.txt`: JSON, 61 values per frame, FrameDuration 0.021.
