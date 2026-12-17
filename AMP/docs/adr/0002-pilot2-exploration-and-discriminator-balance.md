# AMP ADR 0002 · Next pilot "pilot2_code": follow the authors' code where the paper is silent

**Status:** Accepted 2026-12-16 20:34 Berlin. User: "그래? 그러면 일단 우리가 만든 AMP 돌려보고, 돌리는 과정에 AMP for
Hardware를 포팅하는거야 어때." (run our AMP now, and port AMP for Hardware while it runs). Run `pilot2_code` started
19:34 UTC in tmux `amp_pilot2`. History: first version 2026-12-15 (two pilots, 2a/2b), rewritten 2026-12-16 after the
authors' code was read.

## Context
In pilot 1 (AMP ADR 0001 settings, 4096 envs, 2000 iterations), $D$ separated reference and policy completely by
iteration ~250. After that $r_s \approx 0$, and the policy ended in a 0.5 m crouch that slides and circles (devlog
`2026-12-15-pilot-seed1.md`).

The paper audit on 2026-12-16 (devlog `2026-12-16-paper-audit.md`) found no implementation bug. The authors' released
code (`escontra/AMP_for_hardware`) shows that, where the paper is silent, pilot 1 differs from them in five ways:

| | Authors' code | Pilot 1 |
|---|---|---|
| Noise on the joint targets at start | std 1.0 × action scale 0.25 = **0.25 rad** | 1.0 × 0.5 = **0.5 rad** |
| Task reward | $e^{-e^2/0.25}$ (squared) | $e^{-\lvert e\rvert/0.25}$ |
| Effective maxima style : task | 0.7·2 : 0.3·2 = 1.4 : 0.6 | 0.65·1 : 0.35·2 = 0.65 : 0.70 |
| D regularization | weight decay 1e-3 trunk / 1e-1 head; $0.5\,\text{MSE} + 10\,\text{GP}$ | none; $\text{MSE} + 5\,\text{GP}$ |
| D steps per iteration | 5 × 4 = 20 | 2 × 4 = 8 |

The corrected diagnosis ranks D under-regularization and 2× exploration noise first, then the task term being too
strong relative to style (devlog `2026-12-15-pilot-diagnosis.md`, correction section).

## Decision (proposed)
Run **one** pilot, `pilot2_code`, with the same budget as pilot 1 (seed 1, 4096 envs, 2000 iterations, about 25 min).
The rule for every setting:
- where the paper states a value, keep the paper;
- where the paper is silent or ambiguous, use the authors' code;
- keep our deliberate differences (see the last table).

| Setting | Pilot 1 | pilot2_code | Source |
|---|---|---|---|
| Task reward form | abs, σ 0.25 | **squared**, σ 0.25, scales 1.5 / 0.5 | code (paper ambiguous) |
| Mix weights | 0.35 / 0.65 | 0.35 / 0.65 | paper |
| Style coefficient | 1 | **2** (both terms max 2, as in the code) | code |
| Policy std init | 1.0 (= 0.5 rad) | **0.5** (= 0.25 rad, the authors' noise on the targets) | code / paper σ = 0.25 |
| Entropy | 0.01 | 0.01 | code |
| D weight decay | 0 / 0 | **1e-3 trunk / 1e-1 head** | code |
| D loss | paper form | **code form**: $0.5(\text{MSE}_M+\text{MSE}_\pi)+10\,\text{GP}$ | code (Eq. 3 as printed is the other one) |
| D steps per iteration | 2 × 4 | **5 × 4 = 20**, at the PPO mini-batch size | code |
| RSI | always | always (`--rsi-prob 1`) | code: its `reference_state_initialization_prob 0.85` is never read |
| D activation | ELU | ELU | paper |

Command (from the repo root, in the venv):
```
python -m AMP.train --iters 2000 --envs 4096 --seed 1 --run pilot2_code \
  --task-reward squared --task-sigma 0.25 --w-task 0.35 --w-style 0.65 --style-coef 2.0 \
  --init-std 0.5 --entropy-coef 0.01 \
  --disc-wd-trunk 1e-3 --disc-wd-head 1e-1 --gp-form code --disc-epochs 5 --disc-minibatches 4 \
  --rsi-prob 1.0
```
The defaults stay at pilot 1. If this pilot works, a follow-up ADR changes the defaults.

**Remaining known differences** (kept on purpose, or left for later):
| | Authors' code | Ours |
|---|---|---|
| D optimizer | shared Adam with the policy (adaptive LR, ~1e-3) | separate Adam, 1e-4 |
| D activation | ReLU | ELU (paper) |
| GP input | raw expert batch | normalized input |
| Control rate | 30 Hz | 50 Hz (same as ReActor) |
| Commands | $v_x$ (−1, 2), yaw ±1.57 | (0, 1.2), ±1 (our data are forward walks) |
| Domain randomization, observation noise | yes | no (sim-only, same as ReActor) |
| Critic | asymmetric (+ base v, ω) | same observation as the actor |
| Extra D features | — | hands, projected gravity |
| Reference data | 4.5 s dog mocap | 5.5 s human walks, IK feet hover ~2 cm |

After the pilot, produce the same outputs as pilot 1:
- curves;
- rollout check at $v_x$ 0.4 / 0.8 / 1.2 with contact heights 2 / 3 / 5 cm;
- `AMP/diagnose.py`.

**Success criterion:**
- $r_s$ stays clearly above 0 after iteration 500 (step mean of $r_s$ > 0.2);
- pelvis height in the rollouts is near the data (~0.8 m);
- sliding is well below pilot 1;
- no circling at a zero yaw command.

## Fallback (the 2026-12-15 plan)
If pilot2_code still loses style, separate the two remaining suspects:
- (a) only lower the exploration noise (`--init-std 0.25`, i.e. 0.125 rad);
- (b) also slow $D$ down (`--disc-lr 1e-5`, or fewer D steps).

Later options:
- correct the reference height so the stance feet touch the floor;
- more reference walks;
- share $D$'s optimizer with PPO, as the authors do.

## Consequences
- About 25 min of GPU time on ids-rima-01. Pilot 1 stays as the baseline.
- No change to the env physics, data, features or defaults. The new options are tested on CPU (`TestOptions`).
