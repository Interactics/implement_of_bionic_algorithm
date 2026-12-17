# 2026-12-16 — Pilot 3: our AMP with a slow discriminator (D lr 1e-5), one factor (AMP ADR 0003)

**Why.** On the same env and data, the authors' algorithm keeps the style reward ($r_s \approx 0.25$,
$D \approx \pm 0.73$) and ours does not ($r_s \approx 0.04$, $D \approx \pm 0.98$). The main suspect was the speed of
$D$: theirs trains in the policy's KL-adaptive Adam, ours at a fixed 1e-4. The user chose this test on a decision card
(2026-12-16 21:58 Berlin, "Slow our discriminator").

Run 20:59–21:23 UTC, tmux `amp_pilot3`, 0.58 s/iteration. Command = `pilot2_code` + `--disc-lr 1e-5 --run
pilot3_dlr1e-5`. **`args.json` differs from `pilot2_code` only in `disc_lr` (1e-4 → 1e-5) and `run`.**
Evaluation is identical to the other runs: model_1999, $v_x$ 0.4/0.8/1.2, 4 envs each, 10 s, deterministic, pinned
metrics at $h$ = 2/3/5 cm.
- Outputs: `AMP/outputs/pilot3_dlr1e-5/`, `AMP/outputs/runs/pilot3_dlr1e-5/`, `AMP/outputs/eval/pilot3_dlr1e-5/`.
- Overlay of the four runs: `AMP_hw/outputs/compare_4runs.png`.

## Verdict: **partly**
- Slowing $D$ by 10× gives 2–3× more style reward than `pilot2_code`: $r_s$ 0.10–0.16 vs 0.04–0.07, and $D$ at
  ±0.91–0.94 instead of ±0.98.
- It does not reach the authors' level. Their $r_s$ **rises** to 0.25 and $\lvert D\rvert$ falls to 0.73. Ours
  **falls** from 0.17 (it 250) to 0.10 (it 2000), and $\lvert D\rvert$ creeps up to 0.94.
- 1e-5 is at or below the authors' effective rate: median 2.3e-5 in their second half, 20 % of iterations at the 1e-5
  floor. So D speed alone does not explain the gap.
- **The motion is the best of the four runs.** It slides least at $h$ = 2 cm, has no self-penetration, is upright,
  and survives 12/12 (table below). It overshoots at 1.2 m/s (1.36 m/s).

## Four runs (training, mean over ±10 iterations)
| Quantity | pilot 1 | `pilot2_code` | **`pilot3_dlr1e-5`** | `hw_g1_seed1` (authors' alg.) |
|---|---|---|---|---|
| D learning rate | 1e-4 | 1e-4 | **1e-5** | policy's adaptive lr: min 1e-5, median 3.4e-5 (2.3e-5 after it 1000), max 4.4e-3 |
| $r_s$ at it 250 / 500 / 1000 / 1990 | 0.023 / 0.007 / 0.003 / 0.002 | 0.074 / 0.074 / 0.060 / 0.043 | 0.167 / 0.159 / 0.141 / 0.102 | 0.137 / 0.150 / 0.221 / 0.253 |
| $D$(ref) / $D(\pi)$ at 1990 | 1.00 / −1.00 | 0.98 / −0.98 | 0.94 / −0.94 | 0.72 / −0.73 |
| D loss $0.5(\text{MSE}_r+\text{MSE}_\pi)$ at 500 / 1990 | 3e-4 / 2e-5 | 0.015 / 0.007 | 0.050 / 0.026 | 0.038 / 0.088 |
| $r_g$ at 1990 | 0.57 (abs) | 1.42 | 1.36 | 1.31 |
| action noise on targets at 1990 [rad] | 2.93 | 0.31 | 0.10 | 0.20 |
| velocity / yaw error at 1990 | 0.33 / 2.1 | 0.20 / 0.76 | 0.24 / 0.71 | 0.23 / 1.10 |

## Four runs (rollouts)
| $v_x^*$ | measured $v_x$ (p1 / p2 / **p3** / hw) | $\omega_z$ (p2 / **p3** / hw) | pelvis z (p1 / p2 / **p3** / hw) | survived (all) |
|---|---|---|---|---|
| 0.4 | 0.59 / 0.17 / **0.25** / 0.32 | +0.05 / **−0.02** / −0.27 | 0.48 / 0.70 / **0.74** / 0.77 | 4/4 each |
| 0.8 | 0.89 / 0.83 / **0.99** / 0.71 | +0.14 / **+0.16** / −0.15 | 0.48 / 0.78 / **0.78** / 0.77 | 4/4 each |
| 1.2 | 1.26 / 1.17 / **1.36** / 1.04 | +0.13 / **−0.13** / +0.00 | 0.47 / 0.79 / **0.78** / 0.78 | 4/4 each |

Sliding [cm/s] at $h$ = 2 / 3 / 5 cm:

| $v_x^*$ | pilot 1 | `pilot2_code` | **`pilot3_dlr1e-5`** | `hw_g1_seed1` |
|---|---|---|---|---|
| 0.4 | 74 / 76 / 77 | 16 / 18 / 19 | **15 / 19 / 26** | 34 / 35 / 36 |
| 0.8 | 95 / 100 / 103 | 39 / 51 / 82 | **32 / 46 / 93** | 71 / 74 / 76 |
| 1.2 | 122 / 130 / 137 | 46 / 64 / 107 | **31 / 61 / 133** | 86 / 100 / 110 |

| $v_x^*$ | contact frac $h$=2 cm (p2 / **p3** / hw) | self-penetration time (p1 / p2 / **p3** / hw) | ground pen. time (p2 / **p3** / hw) |
|---|---|---|---|
| 0.4 | 0.97 / **0.93** / 0.99 | 0 / 0 / **0** / 0 % | 5 / **0** / 1 % |
| 0.8 | 0.71 / **0.72** / 0.97 | 0 / 2 / **0** / 0 % | 4 / **0** / 2 % |
| 1.2 | 0.67 / **0.62** / 0.88 | 0 / 3 / **0** / 0 % | 6 / **1** / 8 % |

At $h$ = 5 cm, pilot 3's sliding at 0.8 and 1.2 m/s is as high as the others'. With a 5 cm threshold, the swing
foot near the floor counts as contact. That threshold is still the open question in AMP ADR 0001.

The video (`rollout_vx0.8.mp4`) shows upright, alternating steps with the arms at the sides. That is closer to the
reference than the authors' version, which holds the arms up.

## Next suspect, with evidence: the authors' normalizer, together with weight decay
I compared the discriminator input normalizers saved in the checkpoints with the statistics of the reference features
(CPU):

| | normalizer std / reference std (median over features) | normalizer mean offset (in reference std) |
|---|---|---|
| ours, `pilot2_code` / `pilot3_dlr1e-5` | 1.31 / 1.31 | 0.19 / 0.13 |
| authors', `hw_g1_seed1`, it 100 / 500 / 1000 / 2000 | 2.95 / 2.55 / 2.49 / 2.28 | 1.58 / 1.48 / 1.36 / 1.19 |

- Their normalizer is updated with already-normalized states, which is the quirk. Its std is 2.3–3× too large and its
  mean is offset by 1.2–1.6 reference std.
- So their $D$ sees the reference and the policy **squeezed into a 2–3× smaller, shifted region**. To separate them it
  would need 2–3× larger weights, but the output layer carries weight decay 0.1 and the trunk 1e-3.
- That cap on separability fits the facts: their $D$ stays at ±0.73, and their D loss rises (0.03 → 0.09) while ours
  falls.
- Our normalizer tracks the data (std ratio 1.3), so our $D$ can use its full scale.

Weaker suspects:
- **GP on raw inputs.** On their compressed scale, a penalty on raw-input gradients is relatively stronger.
- **The 0.7 / 0.3 mix.** It changes the policy's incentive, not $D$'s ability to separate.

**Test, if wanted (needs the user's decision; not started):** reproduce their effective input scale in our AMP. The
cleanest way is a `--disc-input-scale` option that divides the normalized input by about 2.5, or the authors'
normalizer update copied as an option. This is one factor on top of `pilot3_dlr1e-5`.
