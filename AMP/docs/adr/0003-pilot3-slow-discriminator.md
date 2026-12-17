# AMP ADR 0003 · Pilot 3: slow our discriminator (D learning rate 1e-5), one factor

**Status:** Accepted 2026-12-16 21:58 Berlin. On the decision card "Choose the next AMP experiment on Workstation 1"
the user chose "Slow our discriminator" ("I rerun our version on ids-rima-01 with only the discriminator learning rate
lowered to 1e-5 (about 20 minutes) to test the main suspect."). Run `pilot3_dlr1e-5` started 20:59 UTC.

## Context
On the same env and data, the authors' algorithm (`AMP_hw`, run `hw_g1_seed1`) keeps the style reward:
$r_s \approx 0.25$, $D \approx \pm 0.73$. Ours (`pilot2_code`) loses it: $r_s \approx 0.04$, $D \approx \pm 0.98$
(AMP_hw devlog `2026-12-16-hw-g1-seed1.md`).

The main suspect is the speed of $D$. The authors train $D$ in the policy's Adam with the KL-adaptive learning rate.
In `hw_g1_seed1` that rate (logged once per iteration) was:

| iterations | min | median | mean | max | share at the 1e-5 floor |
|---|---|---|---|---|---|
| 0–2000 | 1e-5 | 3.4e-5 | 7.9e-5 | 4.4e-3 | 19 % |
| 1000–2000 | 1e-5 | 2.3e-5 | 3.5e-5 | 8.6e-4 | 20 % |

Ours uses a fixed 1e-4, about 3–4× their median and mean in the second half.

## Decision
Rerun `pilot2_code` with only `--disc-lr 1e-5`. Everything else is identical: seed 1, 4096 envs, 2000 iterations.
`args.json` differs from `pilot2_code` only in `disc_lr` (1e-4 → 1e-5) and `run`. 1e-5 sits at the lower end of the
authors' effective range, so it slows $D$ at least as much as theirs.

**Reading the result:**
- $r_s$ reaches about 0.25 with $\lvert D\rvert \approx 0.7$: the speed of $D$ explains the difference.
- Otherwise, the next suspects are:
  - the normalizer quirk;
  - the GP on raw inputs;
  - the 0.7 / 0.3 mix;
  - weight decay inside a shared Adam vs our separate Adam.

## Consequences
About 20 min of GPU time. No defaults change. Evaluated exactly like the other runs.
