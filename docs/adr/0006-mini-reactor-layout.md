# ADR 0006 · Directory layout for mini ReActor on Unitree G1

**Status:** accepted (2026-12-09). Step 1 done: phase 1 moved to `BasicRetargeting/`; `Reactor/` created (README only, code arrives step by step)

## Context
The current workspace is one flat pipeline (humanoid IK → PPO tracking → metrics). The next phase is a mini ReActor
(paper Sec. 4–6: retargeting parameters $p$, upper-level TTSA update, PPO tracking) on the **Unitree G1**, first in
MuJoCo on the Mac, later in Isaac Lab on an RTX 5090. The user wants to keep using this workspace and to park the old
pipeline in `BasicRetargeting/`.

Facts that shape the layout:
- Every old script finds its files through `ROOT = Path(__file__).parent.parent` → `ROOT/assets`, `ROOT/outputs`,
  `ROOT/dataset`. Moving `scripts/`, `assets/`, `outputs/` together keeps them working; only the `dataset/` path changes.
- `dataset/` (AMASS CMU, 5 clips) and `.venv/` are needed by both pipelines.
- `docs/` holds one continuous history (devlog, ADR 0001–0005, quizzes, results) that both phases extend.

## Decision
```
workspace/
├── dataset/              shared, git-ignored (AMASS CMU; SMPL+H model later in dataset/smpl/)
├── docs/                 shared: architecture.md, control-architecture.md, adr/, devlog/, results/, quiz/
├── toys/                 T0, T1, … (one stand-alone file per paper section)
├── BasicRetargeting/     phase 1, frozen baseline (git mv, history kept)
│   ├── assets/humanoid.xml
│   ├── scripts/          amass.py … eval_policy.py (unchanged except dataset path)
│   └── outputs/          git-ignored, 3.4 GB of runs stay here
└── Reactor/              phase 2, mini ReActor (scripts run from the workspace root)
    ├── core/             simulator-agnostic, numpy/torch only, batched over N envs
    │   ├── motion.py       AMASS load + SMPL FK (moved from amass.py)
    │   ├── params.py       retargeting parameters p + projection P_P (Sec. 5)
    │   ├── reference.py    g = f(m, p): source motion → robot reference
    │   ├── upper.py        TTSA update of p, eqs. (3)–(7) (Sec. 4)
    │   ├── reward.py       tracking reward, Tab. 1
    │   └── metrics.py      Tab. 3 metrics from body/contact arrays
    ├── sim/mujoco/        MuJoCo backend: G1 env, contacts, rendering (only file that imports mujoco)
    ├── robots/g1/         MJCF from MuJoCo Menagerie (check its LICENSE on download) + keypoint map / limits (yaml)
    ├── train.py           PPO + TTSA loop
    └── outputs/           git-ignored
```
Rules:
1. `core/` never imports a simulator. The backend hands it plain arrays (body positions, contacts, joint state)
   shaped `(N, …)`, so the same core runs with 8 MuJoCo envs now and 4096 Isaac Lab envs later.
2. `sim/isaaclab/` is created only when the workstation work starts (no empty placeholders).
3. Old code is not imported by `Reactor/`; the pieces worth keeping (`amass.py` FK, `metrics.py` logic) are moved
   into `core/` and generalized to the G1.

## Consequences
- `git mv` keeps file history; old devlogs that name `scripts/…` paths stay valid as history, README and
  architecture.md get a "phase 1 lives in BasicRetargeting/" note.
- One-line change in `amass.py`: dataset path → `ROOT.parent / "dataset"`. Old commands become
  `.venv/bin/python BasicRetargeting/scripts/retarget.py …`.
- `toys/t0_artifacts.py` reads the XM430 biped from robot_sim; it is kept as is (T0 numbers), and the G1 gets its
  own baseline table in step S1.
- PPO library: **`rsl_rl`** (user decision, 2026-12-09). It is Isaac Lab's default and only needs torch, so the
  MuJoCo env in S2 exposes rsl_rl's batched `VecEnv` interface and the same training code moves to Isaac Lab.
  SB3 stays only in `BasicRetargeting/`.
