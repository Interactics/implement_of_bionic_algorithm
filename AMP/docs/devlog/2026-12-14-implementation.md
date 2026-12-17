# 2026-12-14 · AMP implementation (code + CPU tests, no GPU)

## Big picture
AMP ADR 0001 was accepted ("그렇게 해. 구현해봐."). AMP is a standalone baseline for the comparison with ReActor.
Today I wrote the whole pipeline. Everything that runs on the CPU is tested: data export, discriminator, replay,
rewards, reward wrapper, discriminator update, scoring, hash check. The Isaac Lab env, `train.py` and
`eval.py rollout` are written but **have never run**: the GPU is busy with the two ReActor ADR 0012 runs, and the
first training needs the user's separate go.

```
IK clips (p = 0) --freeze--> AMP/outputs/motions/raw --export (50 Hz, FK, features)--> walk.npz
walk.npz --RSI + reference (s, s')--> env / discriminator --> PPO (rsl_rl) --> policy --> eval (pinned metrics)
```

Blocks touched (see `AMP/docs/architecture.md`): A0 pinned shared parts, A1 export, A2 core, A3 env, A4 wrapper,
A5 trainer, A6 eval, A7 tests. All of them are new.

## Steps, why, details

### A0 · Pinned shared parts (`AMP/third_party/`)
Why: the user wants no influence from ReActor. The robot and the test metrics must still be the same for a fair
comparison, so AMP keeps a **copy** of them, not a live import. `pin.py pin` copies the G1 MJCF + 35 meshes,
`Reactor/core/metrics.py`, `Reactor/robots/g1/config.py` (FEET/PAIRS, which the probe needs) and the functions
`ancestors`/`probe` (verbatim, from `Reactor/sim/mujoco/kinematic_baseline.py`) and writes `MANIFEST.json` (42 files,
SHA-256). `check()` runs at the start of `train.py`/`eval.py` and warns when a copy was edited or a ReActor
original changed.
Note: `Reactor/core/metrics.py` had uncommitted ADR 0012 edits when I pinned it; the copy is that working-tree
version (the one the ReActor ADR 0012 runs are evaluated with).

### A1 · Motion export (`AMP/data/export.py`)
The IK clips 02_01 and 07_01 are copied once into `AMP/outputs/motions/raw/` (hashes in the git-tracked
`AMP/data/motion_manifest.json`; `outputs/` and `*.npz` are git-ignored). Then: resample 120 → 50 Hz (linear for
root position and joints, slerp for the root quaternion), central differences with `mj_differentiatePos`
(free-joint angular velocity rotated to world), MuJoCo FK for hands (`*_wrist_yaw_link`) and feet
(`*_ankle_roll_link`), features. Result `walk.npz`: 275 frames (143 + 132) = 5.5 s, 80 features.
Sanity: mean base velocity $(1.06, 0.01, -0.09)$ m/s in the base frame, pelvis height 0.76–0.86 m,
projected gravity $(-0.10, -0.01, -0.99)$ (the walk leans slightly forward).
Git: the root `.gitignore` ignores every `data/` folder (AMASS licence), which also hid `AMP/data/`. `AMP/.gitignore`
re-includes it (`!data/`); the frozen `.npz` copies stay ignored.

### A2 · Core (`AMP/core/`, simulator-free)
- `features.py`: $s \in \mathbb{R}^{80}$ = $q$ (29), $\dot q$ (29), $v_b$, $\omega_b$, hands/feet relative to the base in
  the base frame (12), base height, $g_b = R^\top(0,0,-1)$. One function for data and env.
- `discriminator.py`: MLP [1024, 512] ELU, running input normalization (rsl_rl `EmpiricalNormalization`),
  $\mathcal{L}_D = \mathbb{E}_\mathcal{M}[(D-1)^2] + \mathbb{E}_\pi[(D+1)^2] + \tfrac{w_{gp}}{2}\mathbb{E}_\mathcal{M}[\lVert\nabla D\rVert^2]$,
  the gradient taken w.r.t. the normalized input; $r_s = \max[0, 1 - 0.25(D-1)^2]$.
- `replay.py`: FIFO, $10^6$ pairs. `reward.py`: $r_g$, the 0.35/0.65 mix. `motion_lib.py`: pairs never cross a
  clip boundary; RSI states.

### A3 · Env (`AMP/sim/isaaclab/`), untested
`g1.py` is AMP's own asset cfg from the pinned MJCF (PD gains, limits, armature read from it; self-collision on).
`g1_amp_env.py`: `DirectRLEnv`, same simulator settings as written out in the ADR (MJWarp, 4 × 5 ms). Commands
resampled every 10 s, RSI with random heading, termination on height < 0.45 m, tilt > 60° or non-finite state.
The detail that matters for AMP: $s'$ is computed in `_get_dones`, **before** Isaac Lab resets terminated envs, so
the pair $(s, s')$ of a falling env is a real transition, not "fall → reset pose".

### A4/A5 · Wrapper and trainer, untested end to end
`amp_wrapper.py` (rsl_rl `VecEnv`): $r = 0.35 r_g + 0.65 r_s$, pairs into the replay buffer. `train.py`:
`OnPolicyRunner` with actor/critic [512, 256, 128] ELU and legged_gym PPO values; the discriminator update runs in
`runner.iteration_callbacks` (2 epochs × 4 mini-batches of $N \cdot 24 / 4$ pairs each); TensorBoard `AMP/*`,
`disc.csv`, `disc_<it>.pt` next to `model_<it>.pt`, `--seed`, `--resume`.

### A6 · Eval (`AMP/eval.py`)
`score` (CPU, tested) runs the pinned probe and `metrics.table` with one robot-own contact mask, on AMP rollouts and
on ReActor rollout files alike (only read). `rollout` (Isaac, untested) runs a 3 × 3 command grid and stores each
env's first episode in the same `qpos (T, 36)` format, plus commands, velocities, torques for the AMP-only metrics
(tracking error, $\mathrm{CoT} = \sum_j\lvert\tau_j\dot q_j\rvert / (m g \lVert v_{xy}\rVert)$).

First look at the open contact question (`--contact height --h 0.02`):

| File | contact frac | sliding cm/s | floating cm | self pen. time |
|---|---|---|---|---|
| frozen IK clip 07_01 (120 Hz) | 0.14 | 25.9 | 0.97 | 9.8 % |
| ReActor rollout S3psi/07_01_nowrench (50 Hz, pre-ADR-0012, fell) | 0.82 | 35.0 | 0.15 | 0 % |

The IK feet rarely sit within 2 cm of the floor, so the threshold changes the numbers a lot. The threshold has to be
decided before the first evaluation (ADR open question 8).

### A7 · Tests
`CUDA_VISIBLE_DEVICES= python -m unittest AMP.tests.test_cpu -v` → **19 tests OK** (1.7 s): GP equals $\lVert w\rVert^2$
for a linear $D$, loss formula, $D$ learns to separate two Gaussians, $r_s \in [0,1]$, task reward bounds and
mix, FIFO wrap-around, feature invariance to heading, resample/slerp, exact finite-difference velocities (incl.
world angular velocity), export shapes, pairs never cross clips, hash check catches edits and upstream changes,
scoring runs, contact modes, wrapper mixing, discriminator update lowers the loss.

## Not tested (needs Isaac Sim on the GPU)
`g1.py` (MJCF → USD conversion into `AMP/outputs/isaaclab/usd`), `g1_amp_env.py` (Isaac Lab 3.0 API calls copied
in style from the working ReActor env, but this env never ran), `train.py` end to end, `eval.py rollout`.
Expect to fix API details on the first run, as with the ReActor env.

## Next
1. User decides the contact mask (open question 8).
2. When the GPU is free and the user says go: a 1-seed pilot, e.g.
   `python -m AMP.train --iters 2000 --envs 4096 --seed 1 --run pilot_seed1`.

## Addendum: running on another workstation
The user may run AMP on a second workstation. Through git it gets all code, the pinned model and meshes and the
manifests. The motion files stay git-ignored because they are derived from AMASS; they go by rsync and are checked
against `AMP/data/motion_manifest.json`. Steps in `AMP/README.md` ("Run on another workstation").
