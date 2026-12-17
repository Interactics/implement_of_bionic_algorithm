# 2026-12-16 — Which policy is closest to the reference, without trusting its own discriminator? (CPU)

**Why.** Each run's $r_s$ comes from its own discriminator, so the numbers are not comparable across runs. The four
D's differ, and the authors' D sees its inputs through a distorted normalizer (AMP devlog
`2026-12-16-pilot3-disc-lr.md`). To say which policy moves most like the reference walks, we need measures that do not
depend on a run's own D.

Method: `python -m AMP_hw.style_distance` (CPU). It uses the saved rollouts only, nothing re-simulated: model at it
1999/2000, $v_x$ 0.4/0.8/1.2, 4 × 10 s each. Features are the same `state_features` as in training. Full output:
`AMP_hw/outputs/style_distance.md`.

## Verdict
**`pilot3_dlr1e-5` is the most reference-like policy on every D-independent measure.** The ranking is
pilot3 > `pilot2_code` > `hw_g1_seed1` > pilot 1, which is **the sliding ranking, not the $r_s$ ranking** (authors >
pilot3 > pilot2 > pilot 1). All four discriminators, including the authors' own, agree with it. The authors' run has
the highest $r_s$ only because its own D is lenient.

| Measure | ref floor | pilot 1 | `pilot2_code` | **`pilot3_dlr1e-5`** | `hw_g1_seed1` |
|---|---|---|---|---|---|
| NN distance to the reference transitions, all 160 features (RMS/dim, mean) | 0.39 (same clip, ±10 frames excluded) / 0.98 (other clip) | 9.32 | 1.52 | **1.11** | 2.74 |
| … at $v_x$ 0.8 / 1.2 | | 9.17 / 8.58 | 1.14 / 1.21 | **0.91 / 1.03** | 2.72 / 2.80 |
| … joint positions only | 0.25 / 1.17 | 9.51 | 1.28 | **0.66** | 3.77 |
| … end-effector positions only | 0.18 / 0.52 | 7.97 | 0.72 | **0.38** | 1.85 |
| D of pilot 1 on this run (mean) | ref +1.00 | −1.00 | +0.57 | **+0.92** | +0.23 |
| D of `pilot2_code` | ref +0.98 | −1.31 | −0.70 | **−0.17** | −1.15 |
| D of `pilot3_dlr1e-5` | ref +0.94 | −10.3 | −1.53 | **−0.55** | −6.40 |
| D of `hw_g1_seed1` (authors', their normalizer) | ref +0.73 | −2.20 | −0.14 | **+0.04** | −0.47 |

- At 0.8 m/s, pilot 3's distance to the reference (0.91) is about as far as the other reference clip is (0.98). For
  these features it is "as close as another human walk from the same data".
- **The authors' discriminator rates pilot 3's motion (+0.04, r_s 0.76) above its own policy's (−0.47, r_s 0.46).**
  Its policy keeps $r_s \approx 0.25$ in training because this D is lenient: it gives even pilot 1 −2.2, where our D's
  give −1.3 to −10. That is not because the motion is closer.
- Our pilot 3 D is the sharpest judge. It rejects the held-out IK walks (−4.24) and pilot 1 (−10.3). A slow D still
  separates sharply off the data, so its $r_s$ is a pessimistic measure.

## Gait and pose (from world foot heights; contact = within 2 cm of that foot's 5th-percentile height)
| Set | speed m/s | steps/s | stride m | double support | swing clearance m | shoulder pitch | shoulder roll | elbow |
|---|---|---|---|---|---|---|---|---|
| reference 02_01 / 07_01 | 1.00 / 1.15 | (1.05 / 0.76)* | (0.03 / 0.50)* | 0.05 / 0.06 | 0.11 / 0.11 | 0.04 / 0.12 | 0.12 / 0.19 | 0.83 / 0.79 |
| pilot 1, 0.8 | 0.10 | 12.2 | 0.16 | 0.53 | 0.05 | 0.83 | −0.15 | 2.09 |
| `pilot2_code`, 0.8 / 1.2 | 0.75 / 1.11 | 2.5 / 3.0 | 0.69 / 0.81 | 0.03 / 0.02 | 0.12 / 0.12 | 0.05 / 0.03 | 0.11 / 0.14 | 0.89 / 0.86 |
| **`pilot3_dlr1e-5`, 0.8 / 1.2** | 0.92 / 1.23 | 2.1 / 2.3 | 1.01 / 1.27 | 0.07 / 0.01 | 0.14 / 0.14 | −0.01 / 0.11 | 0.13 / 0.22 | 0.87 / 0.79 |
| `hw_g1_seed1`, 0.8 / 1.2 | 0.59 / 1.01 | 7.5 / 7.7 | 0.18 / 0.27 | 0.53 / 0.31 | 0.04 / 0.06 | −0.14 / −0.33 | −0.16 / −0.18 | 0.89 / 0.92 |

\* The reference clips are short (2.6–2.9 s) and the IK feet hover, so the contact detector finds too few
touchdowns: step frequency and stride for the reference are unreliable. Double support, clearance and the arm angles
are reliable.

Reading:
- Pilot 3 and pilot 2 walk with real steps: about 2 steps/s, strides of 0.7–1.3 m, double support 1–7 %
  (reference 5–6 %), and 12–14 cm swing clearance (reference 11 cm). Their arm angles are close to the reference.
- `hw_g1_seed1` shuffles: 7.5 steps/s, short strides of 0.2–0.3 m, 31–53 % double support, 4–6 cm clearance, and
  the shoulders pitched forward (−0.14 to −0.33 rad vs reference +0.04 to +0.12). Those are the raised arms.
- Pilot 1 jitters: 10–13 "steps"/s, a deep elbow bend (2.09 rad) and arms forward.
- At 0.4 m/s every policy mostly stands (double support 0.5–0.94). The reference has no walk that slow.

## What this means
- $r_s$ from a run's own discriminator is not a measure of style quality across runs. The two together that are:
  a fixed judge, and distances in feature space. Use them for the ReActor comparison too.
- The authors' algorithm keeps a high $r_s$ through a lenient D, not through better motion. The pilot 3 change (a
  slow D) made **our** policy more reference-like than theirs on every measure here.
- Caveats: one seed per run, 12 rollouts per run, and only 5.5 s of reference data. The floors show how close two
  different human walks from the same IK pipeline are (0.98). The held-out walks are farther away (3.69, mostly
  gravity, base velocity and joint positions), so they are a different walking style rather than a floor.
