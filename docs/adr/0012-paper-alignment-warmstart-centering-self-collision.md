# ADR 0012 · Align with the paper: warm start, world-frame common-mode removal, self-collision, evaluation

**Status:** accepted (2026-12-14, user: "A 먼저 수행하고 B, C, D 를 돌려."), implemented the same day in
`Reactor/core/metrics.py`, `core/reference.py`, `train.py`, `sim/isaaclab/{assets,g1_tracking_env,play}.py`,
`sim/mujoco/{eval_tracking,s4_isaac,s4_compare}.py`. Applies to new runs (`is_{lower,bilevel}_adr12_seedN`).
Budget decided by the user (2026-12-14, "일단 논문으로 하자 20K으로 설정하자"): **20000 iterations**, as in paper
Tab. 2. The 40000-iteration runs stay as a side result.

Terms: *lower level* = RL tracking only, $p = 0$ (run names `is_s2_*`); *bilevel* = lower + upper level with TTSA
(`is_s3_*`).

## Context
After the 40k runs (lower level 7.38 cm, bilevel 7.66 cm body error against $g(0)$, 1 seed each) the bilevel method
shows no gain over the lower level alone. A code review and a full re-read of the paper against the code
(devlog 2026-12-12-training-fixes, sections "Code review" and "Paper vs code") found that equations 8–17, Tab. 1 and
Tab. 2 are implemented as printed, but:

1. **No warm start.** Paper Fig. 6 marks "Warmstart" at ≈ 1000 iterations and draws the parameter update rate only
   after it (read from the figure; the text does not describe it). Ours updates $p$ from iteration 0, while the
   policy still falls (upper loss 30 → 9.5 in the first 1000 it). In the 40k bilevel run the mean $|p_\text{pos}|$
   reaches 4.2 cm by iteration 1000 and stays at 4.0–4.1 cm to the end: the position offsets were fitted to an
   untrained policy.
2. **Common-mode removal in the wrong frame.** The ADR 0008 amendment subtracts the mean of $p_\text{pos}$ over the
   bodies' *local* nominal frames, assuming they are within 16° of world. That held for the standing nominal pose;
   since the T-pose nominal (ADR 0010) the six arm frames are rotated 90–115.5° (legs, trunk 0–10°). The 40k bilevel
   $p$ has local mean 0 but a world-frame common shift of (−1.4, −0.3, +2.3) cm.
3. **Self-collision is off** in the Isaac asset (`assets.py`, `self_collision=False`). The paper's zero
   self-penetration comes from simulating it. Ours: 1.9–2.5 % of the time (up to 9.4 % on 02_01).
4. **Evaluation:** (a) body error is reported only against $g(0)$, so the bilevel method's learned offsets
   (2–8 cm per body) count as error, while the paper shows its gain as the upper loss against $g(p)$ (Fig. 6: ≈ 0.2
   vs 0.45); (b) IK sliding/floating are measured at the clip rate (120/60 Hz), policies at 50 Hz (IK sliding 12.24
   → 11.79 cm/s at 50 Hz); (c) reference contact = height < 5 cm and speed < 30 cm/s admits moving feet, so sliding is
   ≈ 11–12 cm/s for IK and policies alike (paper Tab. 4, G1: 0.17 / 1.25 / 2.00 cm/s; contact after Shimada et al.
   2020).
5. Small: MuJoCo `--seed` does not reach the env's `rng`; Isaac `take_batch` subsamples with an unseeded generator;
   during ψ < 1 the reference pose is paused but the root velocity targets are the moving clip's.

## Decision

| Part | Now | Proposed | Why |
|---|---|---|---|
| Budget | 20000 (pilots), 40000 (last runs) | **20000** | user's decision: follow the paper |
| Warm start | $p$ updated from iteration 0 | `train.py --warmstart N` (default 1000 with `--ttsa`): the callback still drains D but leaves $p$ unchanged while `it < N` | paper Fig. 6; TTSA's gradient (eqs. 6–7) uses the current rollouts in place of the optimal ones, which is meaningless while the policy falls |
| Common-mode removal | mean over local frames | $w^b = R_t^b\, p^b_\text{pos}$ (world at nominal, $R_t^b = R_\text{align} R^b_\text{nom}$); $w^b \leftarrow w^b - \bar w$; $p^b_\text{pos} = (R_t^b)^\top w^b$ | removes exactly the common translation of all bodies; not in the paper (kept from ADR 0008 because the drift is real) |
| Self-collision | off | `self_collision=True`, USD re-converted, **only if** a smoke test (4096 envs, 200 it) shows no contact-buffer overflow (`njmax`, `nconmax`) and an acceptable slowdown; both methods retrained with it | paper; one of the three metrics the task asks for is collisions |
| ψ < 1 targets | root $v, \omega$ of the moving clip | root $v = \omega = 0$ while the reference is paused | consistent with the paused pose |
| Seeding | env rng / batch subsample unseeded | `--seed` reaches both | reproducible runs per seed |
| Evaluation | error vs $g(0)$; IK at clip rate; contact speed < 30 cm/s | add error vs $g(p)$ and the upper loss $\mathcal L$; IK resampled to 50 Hz; second, strict reference contact: ankle **and** toe low and slower than 10 cm/s (flat-foot stance), reported next to the old one | compare the way the paper does; numbers comparable between IK and policies |

Not changed: Tab. 1 / Tab. 2 values, $\eta = 10^{-4}$ (the paper gives none), $p_z \ge 0$ with $z_\text{nom}(p)$
(ADR 0011), reward clip at 0 and × DT.

## Plan
1. Evaluation changes first (no retraining): recompute the 20k / 30k / 40k tables from the stored rollouts.
2. Implement the training changes, self-checks, smoke test (incl. the self-collision timing).
3. One pair from scratch, 20000 it: lower level seed 1, bilevel seed 2 (≈ 6.5 h in parallel), then evaluation.
4. If the bilevel run now differs from the lower level in $\mathcal L$ / error vs $g(p)$: remaining seeds.

## Consequences
- Earlier bilevel runs are not comparable with the new ones (different upper level, different physics if
  self-collision goes on); they stay as "before ADR 0012".
- Self-collision adds contacts: slower steps and possibly more MJWarp blow-ups (ADR 0011 resets them).
- A warm start of 1000 it leaves 19000 it for the upper level.

## As implemented (2026-12-14)
- **Contact definition:** Shimada et al. 2020's detector could not be looked up (two web searches, no primary source),
  so no threshold is claimed to be theirs. Measured instead: with the old definition (ankle *or* toe low and
  < 30 cm/s) the *source's own* ankle moves at 6–21 cm/s on "contact" frames (heel-off, the human rolls over the toe);
  a robot foot without a toe joint has to move there. The strict definition (both, < 10 cm/s) gives IK sliding
  6.10 cm/s (old 11.79 at 50 Hz). Both are reported.
- **Self-collision:** `newton:selfCollisionEnabled = 1` in the re-converted USD (`usd/g1_2`), 615 shape pairs per env.
  Check: driving the shoulder roll to −1.5 rad from the stand pose stops at −0.19 rad with 0 cm self-penetration.
  Smoke test (4096 envs, 40 it, bilevel): no contact-buffer warnings, 0 blow-ups, 0.71 s/it alone.
- **Warm start:** 1000 it (default of `--warmstart`); the upper loss is logged from iteration 0, and with
  `--upper-log` also in lower-level runs (p stays 0), so both methods have the paper's Fig. 6 curve.
- Both open questions were settled by the user's go for A–D together: self-collision in the same retraining,
  warm start 1000.
