# AMP changelog

Newest first. Decisions: `docs/adr/`, history: `docs/devlog/` (both under `AMP/`).

## 2026-12-14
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
