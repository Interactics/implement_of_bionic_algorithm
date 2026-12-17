# 2026-12-16 — Paper and code audit (Escontrela et al. 2022, arXiv 2203.15103)

User request: "혹시 논문이 제대로 구현되었는지 확인해봐. 그리고 돌려볼거야." Read-only plus CPU tests. No GPU run,
nothing outside `AMP/`.

## Summary
- **No implementation bug.** Every AMP term of the paper is in the code.
- **Correction (later the same day).** The authors' code can now be read at `escontra/AMP_for_hardware`. Where the paper
  is silent or ambiguous, it differs from pilot 1 in ways that matter:
  - the exploration noise on the targets: ours is 2× theirs (0.5 vs 0.25 rad), because the action scale differs;
  - the effective style:task balance: our task term is ~2.5× theirs, relative to style;
  - discriminator regularization: they use weight decay, and their gradient penalty is 4× stronger relative to the MSE;
  - the task reward uses the **squared** error;
  - 20 D steps per iteration (ours 8).
- The first version of this audit called init std 1.0 "unintended, paper 0.25". That framing was wrong, see C11.
- The pilot 1 diagnosis has a correction section with the re-ranked causes (devlog `2026-12-15-pilot-diagnosis.md`).
- Nothing in `AMP/` changed between the pilot 1 diagnosis and this audit. `pin check` is clean.

## Sources
- Paper: arXiv HTML of 2203.15103.
- Authors' code: read through a web fetch on 2026-12-16 (BSD-3); nothing was downloaded into the repo. Files on branch
  `main`:
  - `legged_gym/envs/a1/a1_amp_config.py`
  - `legged_gym/envs/base/legged_robot.py` (`_reward_tracking_*`, `_prepare_reward_function`, `get_amp_observations`,
    `compute_observations`, `reset_idx`)
  - `legged_gym/envs/base/legged_robot_config.py`
  - `rsl_rl/rsl_rl/algorithms/amp_ppo.py`
  - `rsl_rl/rsl_rl/algorithms/amp_discriminator.py`

  I checked the coordinator's reading against these files myself. One correction: `reference_state_initialization_prob
  = 0.85` is set in the config but **never read** in `legged_robot.py`. Their RSI is always on.

## Verdicts
Legend: MATCH, DELIB = deliberate difference (documented), UNINT = unintended difference, NIP = not in the paper.
"Code" = the authors' code.

| # | Item | Paper | Code | Ours (pilot 1) | Verdict vs paper / vs code |
|---|---|---|---|---|---|
| A1 | Task reward | $w_v e^{-\lVert e_v\rVert}+w_\omega e^{-\lvert e_\omega\rvert}$, no σ, weights not given | $1.5\,e^{-\lVert e_v\rVert^2/0.25}+0.5\,e^{-e_\omega^2/0.25}$ (config scale $1.5/dt$, multiplied by $dt$ at setup → 1.5 per step) | $1.5\,e^{-\lVert e_v\rVert/0.25}+0.5\,e^{-\lvert e_\omega\rvert/0.25}$ | DELIB / **UNINT** (abs vs squared). Option `--task-reward squared` |
| A2 | Mix | $0.35\,r_g+0.65\,r_s$ | $0.3\,r_g+0.7\cdot 2\,r_s$ (`amp_task_reward_lerp` 0.3, `amp_reward_coef` 2) | $0.35\,r_g+0.65\,r_s$ | MATCH / **UNINT**: maxima style:task 0.65:0.70 ours vs 1.4:0.6 code. Options `--style-coef --w-task --w-style` |
| A3 | D loss | $\text{MSE}_M+\text{MSE}_\pi+\frac{w}{2}\text{GP}$, $w=10$ | $0.5(\text{MSE}_M+\text{MSE}_\pi)+10\,\text{GP}$; GP passed the raw (un-normalized) expert batch, as read | as paper; GP w.r.t. the normalized input | MATCH / UNINT. Option `--gp-form code` |
| A4 | Style reward | $\max[0,1-0.25(D-1)^2]$ | same, $\times 2$ (A2) | same, no_grad, current D | MATCH |
| B5 | D features | q, q̇, base v, ω, EE positions | q, foot pos (base frame), base v, ω (base frame), q̇, base z | q, q̇, v_b, ω_b, hands+feet (base frame), base z, projected gravity | DELIB: gravity and hands are our only extras |
| B6 | Transition dt | 30 Hz | 0.005 × 6 = 0.03 s | 0.005 × 4 = 0.02 s | DELIB (same as ReActor); motion dt = control dt (test) |
| B7 | (s, s') | transitions | env step | $s'$ before reset; pairs never cross clips | MATCH |
| B8 | D input normalization | not stated | normalizer updated with policy and expert states | updated with ref+policy transitions in D training, not during scoring | MATCH (code) |
| B9 | D optimizer / steps | Adam | **same** Adam as the policy (adaptive LR); weight decay 1e-3 trunk / 1e-1 head; 5×4 = 20 steps per iteration at PPO mini-batch size; replay 1e6 | separate Adam 1e-4, no weight decay, 2×4 = 8 steps | UNINT. Options `--disc-wd-trunk --disc-wd-head --disc-epochs 5`; the shared optimizer stays a known difference |
| C10 | Networks | policy [512,256,128] ELU; D [1024,512] ELU | D: ReLU | ELU | MATCH / DELIB. Option `--disc-activation relu` |
| C11 | Exploration noise | "σ = 0.25" | `init_noise_std` 1.0 × `action_scale` 0.25 = 0.25 rad on the targets; `min_normalized_std` lower clamp | std 1.0 × scale 0.5 = **0.5 rad** | **UNINT: 2× too large.** `--init-std 0.5` gives 0.25 rad |
| C11b | Entropy | not stated | 0.01 | 0.01 | MATCH (code) |
| C12 | Policy obs | q, q̇, orientation, last actions (+ command) | actor 42: gravity, command, q, q̇, last actions; critic adds base v, ω (asymmetric); observation noise | actor and critic: ω_b, gravity, command, q, q̇, last actions; no noise | DELIB |
| C13 | Action | not stated | P control, $q^*=q_0+0.25a$ | $q^*=q_{stand}+0.5a$, clip ±5, ctrl range, MJCF PD | DELIB (G1 PD from MJCF) |
| C14 | PPO batch | 5280 envs, 6 mini-batches | 5480 envs, 24 steps, 5 epochs, 4 mini-batches, lr 1e-3 adaptive, KL 0.01, γ 0.99, λ 0.95, clip 0.2 | 4096 envs, otherwise same as code | MATCH (code) |
| C15 | Reward clip | — | `only_positive_rewards` | none (all our rewards are ≥ 0) | equivalent |
| C16 | Commands | $v_x$ (−1, 2), $v_y$ ±0.3, yaw ±1.57 | same, resample 10 s | (0, 1.2), ±0.3, ±1; 10 s | DELIB (data cover forward walks only) |
| C17 | Domain randomization | friction, mass, pushes, gains | friction 0.25–1.75, mass ±1 kg, push 1 m/s every 15 s, gains ×0.9–1.1, observation noise | none | DELIB (sim-only, same as ReActor) |
| C18 | Termination | — | time-out, falls | falls terminate, time-outs bootstrap | MATCH |
| C19 | RSI | yes | always (the 0.85 prob is never read) | always | MATCH. Option `--rsi-prob` (default 1) |
| D19–22 | Quaternions, joint maps, velocity frames, RSI heading | — | — | tested against MuJoCo (`TestConventions`) | MATCH |
| D23 | Circling a sign bug? | — | — | $\lvert\omega^*_z-\omega_z\rvert$ is symmetric | no |
| E | Shared parts | — | — | pin check clean; eval uses the pinned ReActor metrics | MATCH |

## Changes
**First pass (morning)**
- Quaternion helpers moved from the Isaac env into `core/features.py`.
- `TestConventions`, 5 guard tests.
- `train.py --init-std --entropy-coef --mini-batches`, and `args.json` per run.

**Second pass (after reading the code).** All options default to pilot 1 values, so pilot 1 stays reproducible.
- `core/reward.py`: `task_reward(..., form="abs"|"squared")`, and `mix(..., style_coef)`.
- `core/discriminator.py`: `activation="elu"|"relu"`, `gp_form="paper"|"code"`, and `param_groups(wd_trunk, wd_head)`.
  State-dict keys are unchanged, so old checkpoints still load.
- `core/motion_lib.py`: `default_states` and `mix_rsi` (RSI probability; standing pose otherwise).
- `amp_wrapper.py`: `style_coef`.
- `sim/isaaclab/g1_amp_env.py`: cfg `task_reward_form`, `task_sigma`, `rsi_prob`.
- `train.py`: `parser()`, `build_disc()`, `apply_env_args()`.
  - New flags: `--task-reward --task-sigma --w-task --w-style --style-coef --disc-wd-trunk --disc-wd-head
    --disc-activation --gp-form --rsi-prob`.
  - D steps per iteration are set with `--disc-epochs × --disc-minibatches`.
  - All flags are saved in `args.json`.
- `tests/test_cpu.py`: `TestOptions`, 6 tests: task forms, mix maxima, GP forms, activation and weight-decay groups,
  RSI probability, and CLI defaults = pilot 1.
- 30/30 tests pass.

## Next
AMP ADR 0002 rewritten as one pilot, `pilot2_code` (Proposed, needs the user's go).
