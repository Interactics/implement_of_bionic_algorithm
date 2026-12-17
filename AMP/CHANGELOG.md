# AMP changelog

Newest first. Decisions: `docs/adr/`, history: `docs/devlog/` (both under `AMP/`).

## 2026-12-16
- Pilot 3 `pilot3_dlr1e-5` (ADR 0003, user's card "Slow our discriminator"): pilot2_code + D lr 1e-5 only (args.json
  diff: disc_lr, run). Partly: r_s 0.10–0.16 (pilot2_code 0.04–0.07) but falling, D ±0.94 (authors' ±0.73, r_s 0.25
  rising). Best motion of the four runs: sliding 15/32/31 cm/s at h = 2 cm, no self-penetration, 12/12. Next suspect:
  the authors' normalizer (std 2.3–3× too large, inputs squeezed) together with D weight decay. Devlog
  `2026-12-16-pilot3-disc-lr.md`, overlay `AMP_hw/outputs/compare_4runs.png`.
- Pilot `pilot2_code` (ADR 0002 Accepted, user 20:34 Berlin), 2000 it, 19 min. Upright walk: pelvis 0.78 m (pilot 1
  0.48), sliding 16–46 vs 74–122 cm/s at h = 2 cm, yaw drift +0.05…+0.14 vs −0.3…−0.9 rad/s, 12/12 survive. But D still
  wins: r_s 0.04–0.07 after it 250 (criterion > 0.2 fails); 0.4 m/s command mostly stands. Devlog
  `2026-12-16-pilot2-code.md`. Compared with the authors' algorithm on the same env (`AMP_hw`, run `hw_g1_seed1`): theirs
  keeps r_s ≈ 0.25; see `AMP_hw/docs/devlog/2026-12-16-hw-g1-seed1.md`.
- Paper audit (devlog `2026-12-16-paper-audit.md`): no implementation bug found; pilot 1 diagnosis stands. Moved the
  quaternion helpers from the Isaac env into `core/features.py` (no behaviour change) and added 5 CPU tests
  (quaternion convention vs MuJoCo, quaternion product / RSI heading, joint index maps, control step = motion dt): 24/24
  pass. `train.py --init-std --entropy-coef --mini-batches` (defaults unchanged) and `args.json` per run.
- Authors' code read (`escontra/AMP_for_hardware`): where the paper is silent, pilot 1 differs from it.
  - Exploration noise on the targets is 2× (0.5 vs 0.25 rad).
  - The task reward is abs, not squared.
  - Style:task maxima are 0.65:0.70 vs 1.4:0.6.
  - The discriminator has no weight decay and a 4× weaker GP.
  - D runs 8 steps per iteration vs 20.

  New options, defaults = pilot 1: `--task-reward --task-sigma --w-task --w-style --style-coef --disc-wd-trunk
  --disc-wd-head --disc-activation --gp-form --rsi-prob`, plus 6 CPU tests (30/30 pass). Audit table now has an
  "authors' code" column; the pilot 1 diagnosis has a correction with re-ranked causes. AMP ADR 0002 is rewritten as one
  pilot, `pilot2_code` (Proposed).

## 2026-12-15
- Pilot 1 diagnosis (CPU, `AMP/diagnose.py`, devlog `2026-12-15-pilot-diagnosis.md`): D is not memorizing; the policy
  is jittery from the start (std init 1.0 vs paper 0.25, entropy 0.01 -> std 5.9) and D wins by it ~250; height and
  gravity features are not the cause; IK feet hover ~2 cm. Settings-vs-paper table. Proposed AMP ADR 0002 (two pilots:
  std 0.25 + entropy 0.001, with and without D lr 1e-5).
- Pilot seed 1 (4096 envs, 2000 it, 25 min): trains without errors; policy follows the command and survives 12/12
  rollouts, but D separates reference and policy completely by ~it 300 ($r_s \approx 0$), the action std grows to 5.9
  and the gait is a low crouch that slides (74–136 cm/s). Devlog `2026-12-15-pilot-seed1.md`; options for the next
  run listed there (need the user's decision).
- `viz.py`: training curves PNG from TensorBoard, MuJoCo (EGL) rollout videos. `eval.py rollout --vx --wz`.
- First Isaac Sim run: smoke test (64 envs, 20 iterations) passes end to end (devlog `2026-12-15-smoke-test.md`).
- Fix: `sim/isaaclab/convert_usd.py`, one-time MJCF -> USD conversion with Kit (kitless spawn has no MJCF importer);
  AMP's own USD cache in `AMP/outputs/isaaclab/usd/`. README: conversion step added.

## 2026-12-14
- README: "Run on another workstation" (env versions, git pull, rsync + sha256 check of the git-ignored
  motion files, pin check, CPU tests, smoke test). Motion files stay out of git (AMASS licence).
- **Implementation** (AMP ADR 0001 accepted): `third_party/` pinned G1 MJCF + meshes, metrics, probe with SHA-256
  manifest and check; `data/export.py` (IK clips 02_01, 07_01 frozen -> 50 Hz motion file, 80 features);
  `core/{features,motion_lib,discriminator,replay,reward}.py`; `sim/isaaclab/{g1,g1_amp_env}.py`; `amp_wrapper.py`;
  `train.py`; `eval.py` (score, rollout); `tests/test_cpu.py` (19 CPU tests pass). Isaac Lab env, training and
  rollout are not run yet (GPU busy, needs the user's go). Docs: `docs/architecture.md`, devlog
  `2026-12-14-implementation.md`, quiz `docs/quiz/2026-12-14-quiz-01.md`.
- Package skeleton: `AMP/README.md` (purpose, planned layout, docs rule).
- AMP ADR 0001 *Proposed*: AMP on G1 with velocity commands, LSGAN discriminator, IK vs ReActor clips as data sources
  (`docs/adr/0001-amp-adversarial-motion-priors.md`). First drafted as ReActor `docs/adr/0013`, moved to `AMP/docs/` so
  the two ADR series stay apart.
- AMP ADR 0001: *Evaluation* section. Shared metrics are ReActor's (`Reactor/core/metrics.py`) under one robot-own
  contact mask; body error is not defined for AMP; command tracking, CoT and style score are secondary and AMP-only.
  New open question 8 (contact-mask thresholds).
- AMP ADR 0001 reframed (user: AMP is a baseline for comparing with ReActor, ReActor must not influence it): data
  option (b) (ReActor-refined clips) and the AMP(a)-vs-AMP(b) design removed; IK clips only; shared with ReActor only
  the G1 model and the metric functions; new open question 6 (import vs pinned copy, recommendation: pinned copy).
- Devlog: `docs/devlog/2026-12-14-survey-and-design.md`.
