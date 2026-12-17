# AMP_hw changelog

Newest first. Decisions: `docs/adr/`, history: `docs/devlog/`.

## 2026-12-16
- `style_distance.py` (CPU, saved rollouts): D-independent closeness to the reference. Ranking on every measure (NN
  feature distance overall / joints / end-effectors, gait, arm pose, and all four discriminators as cross-judges):
  pilot3_dlr1e-5 > pilot2_code > hw_g1_seed1 > pilot 1, i.e. the sliding ranking, not the r_s ranking. The authors' D
  rates pilot 3 (+0.04) above its own policy (−0.47): its high r_s comes from a lenient D. hw_g1_seed1 shuffles (7.5
  steps/s, 0.2–0.3 m strides, arms raised). Devlog `2026-12-16-style-distance.md`.
- `hw_g1_seed1` done and evaluated (devlog `2026-12-16-hw-g1-seed1.md`). The authors' algorithm keeps the style reward
  on our G1 (r_s 0.25 at it 2000, D ±0.73; ours 0.04 / 0.002), but the gait is not better: arms held up, feet on the
  ground 88–99 %, sliding 71–86 cm/s at 0.8/1.2 m/s (pilot2_code 39–46). First suspect: the shared adaptive-LR
  optimizer (D at 1e-5…7e-5). Three-run overlay `outputs/compare_3runs.png`.
- GPU: smoke test passed (64 envs, 20 it, rollout path too); `hw_g1_seed1` (4096 envs, 2000 it, seed 1) started
  20:03 UTC. `compare.py` (one table and overlaid curves for our runs and port runs), `g1/style_log.py` (logs r_s and
  D(π) of their runner without editing it). Devlog `2026-12-16-smoke-and-run.md`.
- G1 adapter (CPU), as relayed by the coordinator: `g1/adapter.py`, `g1/runner.py` (their runner verbatim, our data via
  `G1AMPLoader`), `train_g1.py`, `g1/eval_rollout.py`, 5 adapter tests (13/13 total). ADR 0001 has the "who decides
  what" table and is Accepted for G1 (choice relayed by the coordinator).
- Start of the port (user: "돌리는 과정에 AMP for Hardware를 포팅하는거야 어때."). Clone of `escontra/AMP_for_hardware` at
  `bfb0dbd` (git-ignored), their rsl_rl fork vendored as `AMP_hw.amp_rsl_rl` (import rename only), 8 CPU tests incl.
  their-vs-our discriminator cross-check (agree under identity normalization; GP-input and normalizer-update
  differences measured). ADR 0001 (Proposed): scope G1 / A1 / ladder, needs the user's choice.
