# AMP — Adversarial Motion Priors on Unitree G1

Status: **implemented, CPU-tested; never run on Isaac Sim yet** ([AMP ADR 0001](docs/adr/0001-amp-adversarial-motion-priors.md),
*Accepted*; blocks in [docs/architecture.md](docs/architecture.md)).

## Usage (from the workspace root, `~/venvs/reactor-isaac`)
```
python -m AMP.third_party.pin check                       # pinned ReActor parts unchanged?
python -m AMP.data.export                                 # IK clips -> AMP/outputs/motions/walk.npz (CPU)
CUDA_VISIBLE_DEVICES= python -m unittest AMP.tests.test_cpu -v   # 19 CPU tests
python -m AMP.train --iters 2000 --envs 4096 --seed 1 --run pilot_seed1   # GPU, needs the user's go
python -m AMP.eval rollout --checkpoint AMP/outputs/runs/pilot_seed1/model_N.pt   # GPU
python -m AMP.eval score AMP/outputs/eval/pilot_seed1/rollouts   # CPU; also works on ReActor rollout files
```

## Purpose
A standalone AMP baseline (Escontrela et al. 2022, arXiv 2203.15103; Peng et al. 2021) on the same G1 (29 DoF,
Menagerie MJCF) and the same Isaac Lab 3.0 + rsl_rl 6.1 stack, **used to compare against ReActor**. ReActor must not
influence it (user, 2026-12-14): AMP uses none of ReActor's method or results (no learned $p$, no ReActor policies or
rollouts, no root wrench, no phase $\psi$, no ReActor reward or hyperparameters).

Shared with ReActor, only so that the comparison is fair: the G1 robot model and the evaluation metric functions.
Reference data: the kinematic IK-retargeted clips ($p = 0$, no learning), as in the paper, copied once into
`AMP/outputs/motions/`. Details: [AMP ADR 0001](docs/adr/0001-amp-adversarial-motion-priors.md).

## Layout

```
AMP/
├── README.md
├── CHANGELOG.md
├── docs/
│   ├── adr/               AMP decisions, own numbering (0001, 0002, ...)
│   ├── devlog/            AMP history, newest last
│   ├── quiz/              concept quizzes
│   └── architecture.md    block, interface and sequence diagrams
├── third_party/           pinned copies of the shared parts (G1 MJCF, metrics, probe) + MANIFEST.json, pin.py
├── tests/test_cpu.py      CPU unit tests
├── data/
│   ├── motion_manifest.json   hashes of the frozen IK clips
│   └── export.py          frozen copy of the IK clips -> AMP motion file (50 Hz, discriminator features)
├── core/                  simulator-free (torch / numpy)
│   ├── features.py        discriminator state features s (80), shared by export and env
│   ├── motion_lib.py      load AMP motion files, sample (s, s') pairs and RSI states
│   ├── discriminator.py   MLP [1024, 512] ELU, LSGAN loss + gradient penalty, style reward
│   ├── replay.py          FIFO buffer of policy (s, s') pairs
│   └── reward.py          velocity-command reward r_g, mixing r = 0.35 r_g + 0.65 r_s
├── sim/isaaclab/
│   ├── g1.py              AMP's own G1 asset cfg (from the shared MJCF)
│   └── g1_amp_env.py      DirectRLEnv: velocity commands, RSI, amp_obs in extras
├── amp_wrapper.py         rsl_rl VecEnv wrapper: replaces the env reward by the mixed reward
├── train.py               OnPolicyRunner + discriminator update in an iteration callback
├── eval.py                shared metrics (penetration, sliding, floating, falls) + AMP-only diagnostics
└── outputs/               git-ignored: motions/, runs/<run>/
```

Same rules as `Reactor/`: `core/` never imports a simulator; run from the workspace root as modules
(`python -m AMP.train ...`). `Reactor/` is never modified.

## Docs rule
AMP decisions and history are recorded under `AMP/docs/` (`adr/`, `devlog/`) and in `AMP/CHANGELOG.md`, separate from
the ReActor docs in the root `docs/` and `CHANGELOG.md`. AMP ADRs are numbered from 0001; a ReActor decision is cited
as "ReActor ADR NNNN".
