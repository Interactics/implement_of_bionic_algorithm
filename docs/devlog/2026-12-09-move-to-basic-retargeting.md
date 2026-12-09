# 2026-12-09 — Phase 1 moved to `BasicRetargeting/`

**Blocks changed:** B1–B8 (location only, no behaviour change). Decision: [ADR 0006](../adr/0006-mini-reactor-layout.md).

## Why
The workspace stays in use for phase 2 (mini ReActor on Unitree G1, `Reactor/`). The humanoid IK + PPO pipeline becomes a frozen baseline next to it.

## What
- `git mv scripts assets → BasicRetargeting/` (history kept); `outputs/` (git-ignored, 3.4 GB) moved with plain `mv`.
- `dataset/`, `docs/`, `toys/`, `.venv/` stay at the workspace root.
- `amass.py`: new `WS = ROOT.parent` (workspace root). Dataset paths and the `source` clip path stored in `outputs/retarget/*.npz` (`dataset/CMU/...`, relative to the workspace) now resolve against `WS`; assets/outputs still against `ROOT`.
- Usage lines in every script, `train_queue.sh`, README and `architecture.md` now say `BasicRetargeting/scripts/…`. Run everything from the workspace root.

## Check
Same numbers as before the move ([results](../results/2026-11-26-ik-vs-rl.md), 07_01 walk):

| Check | Result |
|---|---|
| `metrics.py --check` | ok |
| `metrics.py` IK 07_01 | ground 12 % / 1.5 cm, self 10 % / 2.4 cm, slide 44.9 cm/s, float 1.5 cm |
| `eval_policy.py` 07_01 RL | 0/20 falls, body err 6.8 / 36.1 cm, slide 23.1 cm/s |
| `TrackingEnv` reset | obs (228,) |
