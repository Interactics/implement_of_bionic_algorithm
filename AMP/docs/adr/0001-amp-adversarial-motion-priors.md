# AMP ADR 0001 · AMP (Adversarial Motion Priors) on G1 as an independent baseline in `AMP/`

**Status:** Accepted (2026-12-14, user: "그렇게 해. 구현해봐."), implemented the same day (code + CPU tests; the
Isaac Lab parts are not run yet, see devlog `2026-12-14-implementation.md`). First drafted as ReActor
`docs/adr/0013`, moved here and reframed as an independent baseline the same day. One question stays open
(contact mask, below).

## Purpose
**Decision (user, 2026-12-14):** "이 스레드의 목적은 AMP를 만드는거야. 왜냐하면 내가 AMP를 비교하는 데에 쓸거거든.
그러니 Reactor가 막 영향을 끼친다 그런거 하면 안돼."

AMP is a **baseline to compare ReActor against**. ReActor must not influence it: AMP uses nothing that ReActor's
method produces or tunes, and a later change in `Reactor/` must not change AMP's behaviour or results. An earlier
draft of this ADR used ReActor-refined clips as AMP data; that is dropped.

## Context
Method: Escontrela et al. 2022, *Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions*,
arXiv 2203.15103 (AMP from Peng et al. 2021). A policy follows a velocity command; a discriminator trained on mocap
gives a style reward.

Survey (2026-12-14, workstation `ids-rima-01`):

| Item | Where | Notes |
|---|---|---|
| rsl_rl | `~/venvs/reactor-isaac`, **6.1.0** | PPO, SAC, distillation, RND, symmetry; **no AMP / discriminator**; `OnPolicyRunner.iteration_callbacks` exists |
| Isaac Lab | 3.0.0 | ships `isaaclab_tasks/contrib/humanoid_amp` (skrl-based; skrl **not installed**; own MJCF humanoid) |
| G1 model | `Reactor/robots/g1/g1.xml` | Menagerie 29-DoF MJCF (third-party data file, not ReActor's method) |
| Kinematic IK clips | `Reactor/outputs/s1b_ik/<clip>/ik.npz` | per-frame IK with $p = 0$ (no learning): `qpos` (T, 36) = root pos 3 + quat **wxyz** 4 + 29 joints (MuJoCo order), `fps` 120 (60_01: 60) |
| Metrics | `Reactor/core/metrics.py` | penetration, sliding, floating (shared test metrics, see *Evaluation*) |

Clips (mean root speed of the IK clip): 02_01 walk 1.01 m/s (343 frames @ 120 Hz), 07_01 walk 1.17 m/s (316),
05_02 0.20 m/s (1123), 05_06 0.43 m/s (885), 60_01 0.33 m/s (2242 @ 60 Hz).

## Decision

### Independence from ReActor
| Shared with ReActor (same test conditions) | How AMP uses it | Never used by AMP |
|---|---|---|
| Robot: G1 MJCF `Reactor/robots/g1/g1.xml` | read as a data file (import or pinned copy: open question 6); AMP builds its **own** Isaac Lab asset cfg (`AMP/sim/isaaclab/g1.py`) with every setting written out (PD from the MJCF, self-collision on) | `Reactor/sim/isaaclab/assets.py` (its settings change with ReActor ADRs, e.g. self-collision in ReActor ADR 0012) |
| Source motions: the same CMU clips | **frozen copy** of the kinematic IK clips ($p = 0$) into `AMP/outputs/motions/` with a manifest (source path, SHA-256, date); AMP reads only its copy | learned $p$ (`p_*.npz`), IK on $g(p)$, ReActor policy rollouts |
| Evaluation metric functions | same functions, user decision: same metrics at test time (import or pinned copy: open question 6) | — |
| — | — | ReActor's tracking env, reward (Tab. 1), reference $g(p)$, TTSA, `Reactor/train.py` and its PPO settings, root wrench |

Why share anything: the comparison is only fair on the same robot and with the same test metrics (user decision,
*Evaluation*). Nothing else is shared. No ReActor method element enters AMP training: no root wrench, no phase
$\psi$ / learned initialization, no $p$ / TTSA, no ReActor reward terms, no ReActor checkpoints or outputs of ReActor
training. Hyperparameters come from the AMP paper or are tuned for AMP, never copied from ReActor runs.

How to keep even the shared parts from coupling AMP to later ReActor changes is open question 6 (recommendation
there); no code is copied yet.

### Package
New top-level `AMP/`; `Reactor/` is never modified. `AMP/core/` is simulator-free, the Isaac Lab code lives in
`AMP/sim/isaaclab/`. Run from the workspace root as modules (`python -m AMP.train ...`).

### MDP
- **Robot:** Unitree G1, AMP's own asset cfg built from the shared MJCF (see above). Actions: the 29 PD setpoints only,
  $q^\*= q_\text{stand} + 0.5\,a$; no root wrench.
- **Command:** $c = (v^\*_x, v^\*_y, \omega^\*_z)$, resampled every few seconds per env (range: open question 3).
- **Policy observation:** base angular velocity, projected gravity, command, $q - q_\text{stand}$, $\dot q$, last action.
- **Task reward**
  $$r_g = w_v \exp\!\left(-\lVert v^\*_{xy} - v_{xy}\rVert\right) + w_\omega \exp\!\left(-\lvert \omega^\*_z - \omega_z\rvert\right)$$
  with base-frame velocities.
- **Style reward** from the discriminator $D$ on a transition $(s, s')$:
  $$r_s = \max\!\left[0,\; 1 - 0.25\,\big(D(s, s') - 1\big)^2\right]$$
- **Total:** $r = 0.35\, r_g + 0.65\, r_s$.
- **Start:** reference state initialization (RSI) from AMP's motion file: root height/orientation, joint positions and
  velocities from a random frame of a random clip, base yaw randomized.
- **Termination:** base height too low or torso contact with the ground; time-out 20 s.

### Discriminator
- **Features** of one state $s$ (base frame): joint positions (29), joint velocities (29), base linear velocity (3),
  base angular velocity (3), end-effector positions of both hands and feet relative to the base (4 × 3), base height
  (1), projected gravity (3) → 80 per state, 160 for $(s, s')$. $s'$ is the next control step (20 ms).
  `AMP/core/features.py`, the same function for the motion file and the env.
- **Network:** MLP [1024, 512], ELU, linear output; input normalized with running mean/std.
- **Loss** (least-squares GAN, gradient penalty on reference samples, $w_{gp} = 10$):
  $$\mathcal{L}_D = \mathbb{E}_{\mathcal{M}}\big[(D(s,s') - 1)^2\big] + \mathbb{E}_{\pi}\big[(D(s,s') + 1)^2\big]
  + \frac{w_{gp}}{2}\, \mathbb{E}_{\mathcal{M}}\big[\lVert \nabla_{(s,s')} D(s,s') \rVert^2\big]$$
  $\mathcal{M}$ = reference transitions, $\pi$ = policy transitions from the replay buffer.
- **Replay buffer:** FIFO of policy $(s, s')$ pairs (size e.g. $10^6$).

### Policy and training
- PPO from rsl_rl 6.1 (`OnPolicyRunner`), actor and critic MLP **[512, 256, 128] ELU**; PPO settings are the usual
  legged_gym values (γ 0.99, λ 0.95, clip 0.2, entropy 0.01, lr 1e-3 adaptive, 24 steps, 5 epochs × 4 mini-batches),
  written in `AMP/train.py`, not taken from ReActor.
- **Integration without patching rsl_rl:** a `VecEnv` wrapper reads `extras["amp_obs"]` $(s, s')$, computes $r_s$
  with the current $D$ (no grad), returns $r = 0.35 r_g + 0.65 r_s$ to PPO and pushes the pair into the replay
  buffer. A runner iteration callback updates $D$ on reference and replay batches ($D$ lags PPO by one iteration).
- **Isaac Lab skrl example not used:** it needs skrl (an extra install) and a different runner; we take only the
  idea of an `amp_obs` buffer in `extras`.

### Reference data
`AMP/data/export.py`: frozen copy of the kinematic IK clips → one AMP motion file (`AMP/outputs/motions/`):
`qpos` resampled to 50 Hz, joint velocities by finite differences, base velocities in the base frame, end-effector
positions by MuJoCo FK on the G1 MJCF, plus the RSI states and the manifest.

### Evaluation
**Decision (user, 2026-12-14: "평가 지표 그러면 일단 같은거 써. 어차피 테스트할때는 같아야하니까."):** use the same
evaluation metrics as ReActor for now, because at test time they must be the same.

**Primary metrics (shared with ReActor):** called from `Reactor/core/metrics.py` with the same thresholds and units;
AMP does not reimplement them.
- `penetration()` for ground and self contact: share of frames > 1 cm and mean depth [cm]
- `sliding()`: mean horizontal foot speed while in contact [cm/s]
- `floating()`: mean foot–floor gap while in contact [cm]
- fall rate

**One contact definition for both sides.** ReActor takes the contact mask from the human clip
(`reference_contact`); AMP has no time-aligned human clip. So one **robot-own contact mask** is defined (per foot:
the `*_ankle_roll_link` is low and slow, measured on the robot; thresholds: open question 8). Any ReActor-vs-AMP table
re-scores the ReActor rollout files with this same mask. This only reads existing rollouts at evaluation time: no
change to the `Reactor/` code or to ReActor's own Tab. 3 numbers, and nothing flows back into AMP's training.

Caveat: with a robot-own mask, floating is small by construction, because a foot counts as in contact only when it
is low. It is still reported on both sides with the same mask.

| Metric | ReActor | AMP | Why |
|---|---|---|---|
| Ground / self penetration | `penetration()` | same function | physical quality, needs no reference |
| Foot sliding | `sliding()`, reference mask (own Tab. 3); robot-own mask (shared table) | `sliding()`, robot-own mask | same mask on both sides in the shared table |
| Foot floating | `floating()`, as above | `floating()`, robot-own mask | as above; near 0 by construction with this mask |
| Fall rate | yes | yes | robustness |
| Body error vs $g(p)$ | yes | **not defined** | AMP has no time-aligned reference |
| Command tracking error $\lVert v^*_{xy}-v_{xy}\rVert$, $\lvert\omega^*_z-\omega_z\rvert$ | — | secondary, AMP-only | ReActor has no command |
| Mechanical cost of transport | — | secondary, AMP-only | efficiency, reported in the AMP paper |
| Style score | — | secondary, AMP-only | closeness to the mocap |

**Secondary / diagnostic metrics (AMP-only, not in the shared table):** command tracking error; mechanical cost of
transport $\mathrm{CoT} = \frac{\sum_j \lvert \tau_j \dot q_j \rvert}{m\, g\, \lVert v_{xy}\rVert}$ (Escontrela et al.
2022); a style score (a fixed evaluation discriminator, or the distance to the nearest reference state).

**Contact mask (still open):** implemented as `AMP/eval.py --contact {height,height_speed} --h --v`, default
`height`, $h = 2$ cm, marked PROVISIONAL in every output. To be decided before the first evaluation.

**Comparison design:** ReActor vs AMP on the same robot, the same source clips and the shared metrics above, with the
same contact mask. Each method is trained with its own settings; neither uses the other's outputs.

### New in `AMP/`
`data/export.py`, `core/{motion_lib,discriminator,replay,reward}.py`, `sim/isaaclab/{g1,g1_amp_env}.py`,
`amp_wrapper.py`, `train.py`, `eval.py`.

```mermaid
flowchart LR
    subgraph Shared["Shared test conditions (read-only)"]
        MJ[("G1 MJCF<br/>Reactor/robots/g1/g1.xml")]
        IK[("kinematic IK clips, p = 0<br/>s1b_ik/&lt;clip&gt;/ik.npz")]
        MET["Reactor/core/metrics.py"]
    end
    subgraph AMP["AMP/ (independent)"]
        EX["data/export.py<br/>frozen copy + manifest, 50 Hz, FK"]
        ML[("AMP motion file")]
        G1["sim/isaaclab/g1.py<br/>own asset cfg"]
        AE["g1_amp_env.py<br/>command c, RSI, r_g"]
        W["amp_wrapper.py<br/>r = 0.35 r_g + 0.65 r_s"]
        PPO["OnPolicyRunner<br/>actor/critic 512-256-128"]
        RB[("replay buffer<br/>policy (s, s')")]
        D["Discriminator<br/>1024-512, LSGAN + GP"]
        EV["eval.py"]
    end
    IK --> EX --> ML
    MJ --> EX
    MJ --> G1 --> AE
    ML -->|RSI states| AE
    AE -->|obs, r_g, amp_obs| W
    W -->|obs, r| PPO
    PPO -->|actions 29| AE
    W -->|"(s, s')"| RB
    W -->|"D(s, s') → r_s"| D
    ML -->|"reference (s, s')"| D
    RB -->|"policy (s, s')"| D
    PPO -. iteration callback .-> D
    PPO -->|policy| EV
    MET --> EV
```

## Consequences
- AMP is an independent package and baseline; `Reactor/` stays untouched and its runs keep going. AMP results do not
  change when ReActor code or runs change (own asset cfg, frozen data copy).
- One more GPU job per AMP run. The current two ReActor runs use 12.6 / 32.6 GB and 98 % utilization, so AMP runs
  should wait until they finish.
- AMP keeps its own docs (user, 2026-12-14): `AMP/docs/adr/` (own numbering from 0001), `AMP/docs/devlog/`,
  `AMP/CHANGELOG.md`. ReActor ADRs are cited as "ReActor ADR NNNN".

## Resolved questions (user, 2026-12-14: "그렇게 해. 구현해봐.")
1. **Data:** the kinematic IK clips ($p = 0$) as the common starting point, copied once into `AMP/outputs/motions/raw/`
   and frozen (hashes in `AMP/data/motion_manifest.json`).
2. **Clips:** the two walks, 02_01 and 07_01 (275 frames = 5.5 s at 50 Hz in total).
3. **Commands:** $v_x \in [0, 1.2]$, $v_y \in [-0.3, 0.3]$ m/s, $\omega_z \in [-1, 1]$ rad/s.
4. **Task reward:** $w_v = 1.5$, $w_\omega = 0.5$, scales $\sigma_v = 0.25$ m/s, $\sigma_\omega = 0.25$ rad/s inside the
   exponent; $r = 0.35 r_g + 0.65 r_s$.
5. **Discriminator:** paper features + base height + projected gravity (80 per state); Adam lr $10^{-4}$, replay
   $10^6$ pairs, 2 epochs × 4 mini-batches per PPO iteration, LSGAN + gradient penalty $w_{gp} = 10$.
6. **Shared parts:** pinned copies under `AMP/third_party/` (G1 MJCF + meshes, `metrics.py`, `config.py`, the
   `probe` function) with SHA-256 manifest and `check()`, which warns when a copy was edited or a ReActor original
   changed. No imports from `Reactor/`.
7. **Budget:** implement now, CPU tests only. No GPU training and no Isaac Sim launch while the ReActor ADR 0012 runs
   are live; the first training is a 1-seed pilot that needs the user's separate go.

## Open question
8. **Robot-own contact mask:** height only ($\text{gap} < h$) or height + speed, and $h$. Recommendation: height only
   (a speed limit would hide sliding, which is what we measure). First data point (devlog): on the frozen IK clip
   07_01 only 14 % of the foot-frames have a gap below 2 cm (the IK feet rarely touch the floor exactly); on a
   ReActor rollout of the same clip 82 %. So $h$ must be chosen with both kinds of data in view, before the first evaluation.
