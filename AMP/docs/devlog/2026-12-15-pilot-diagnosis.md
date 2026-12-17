# 2026-12-15 · Why the discriminator won in pilot seed 1 (CPU diagnosis)

## Why
In pilot seed 1, $D$ separated reference and policy completely from about iteration 250. After that $r_s \approx 0$,
the policy optimized only the task reward and ended in a crouched, sliding gait (devlog `2026-12-15-pilot-seed1.md`).
Before changing anything I checked, on the CPU and with the saved discriminators (`disc_{100,200,300,500,1000,latest}.pt`),
what $D$ actually uses: memorization, a data/simulator feature mismatch, the two features we added beyond the paper,
kinematic artifacts in the IK clips, and our deviations from the paper's settings. New tool: `AMP/diagnose.py`
(raw output `AMP/outputs/pilot_seed1/diagnosis.txt`). No GPU, no training, no setting changed.

## Big picture
**Most likely cause: the training balance, not the data or the features.** $D$ generalizes (it is not memorizing),
but it became confident too early, while our policy explored with 4× the paper's initial noise. Once $D(\pi) \le -1$,
the style reward is exactly 0 and gives no gradient, and nothing pulls the policy back towards the data.

## a) Memorization: not supported
Mean $D$ (and $r_s$) on sets the discriminator never trained on:

| Set | $D$ it 100 | it 300 | it 1000 | it 1999 |
|---|---|---|---|---|
| reference (training clips) | +0.97 | +1.00 | +1.00 | +1.00 |
| reference + noise 1 / 5 / 20 % of feature std | +0.97 / +0.97 / +0.93 | +1.00 / +1.00 / +0.96 | +1.00 / +1.00 / +0.99 | +1.00 |
| reference time-reversed $(s', s)$ | +0.94 | +0.97 | +0.99 | +1.00 |
| held-out IK clips 05_02 / 05_06 / 60_01 (not walks) | −1.73 / −2.36 / −1.23 | −0.86 / −0.87 / −0.83 | −0.51 / −0.76 / −0.07 | −0.14 / −0.54 / +0.37 |
| final policy rollouts (deterministic) | −4.00 | +0.57 | −0.99 | −1.00 |
| final policy, first 5 steps after RSI | −3.64 | −0.57 | −1.02 | −1.00 |

- Noise up to 20 % of a feature's spread and even time reversal leave $D = +1$: $D$ does **not** key on exact samples.
- Held-out human motions drift towards "reference" during training (60_01: −1.23 → +0.37): $D$'s notion of
  reference gets broader, the opposite of memorizing.
- The final policy's states were rated reference-like by $D_{300}$ (+0.57) and then pushed to −1: the usual
  adversarial chase, where $D$ moves its boundary as soon as the policy gets close. The policy lost that race.
- States a few steps after RSI (still close to the data) are already −1 for late $D$s: the giveaway appears
  immediately after the policy acts (see b, joint velocities).

## b) Feature groups: reference vs final-policy states
Best single-feature AUC (1 = perfectly separable) and balanced accuracy of a linear classifier on that group alone:

| Group | Reference | Policy (it 1999) | Best 1-feature AUC | Linear acc. |
|---|---|---|---|---|
| joint positions | mean abs 0.16 rad | mean abs 0.91 rad | 1.000 | 0.999 |
| joint velocities | std 1.1 rad/s, p99 5.5 | std 4.1 rad/s, p99 26.6 | 0.605 | 0.504 |
| base lin. velocity | (1.06, 0.01, −0.09) | (0.91, 0.01, −0.28) | 0.709 | 0.627 |
| base ang. velocity | std (0.34, 0.28, 0.86) | std (1.38, 2.10, 2.09) | 0.597 | 0.576 |
| end-effector positions | | | 1.000 | 0.998 |
| base height | 0.81 ± 0.02 m | 0.51 ± 0.04 m | 0.996 | 0.990 |
| projected gravity | (−0.10, −0.01, −0.99) | (−0.28, −0.29, −0.91) | 1.000 | 0.991 |
| all 80 / all without height + gravity | | | | 0.998 / 0.998 |

The final policy is separable from almost every posture group alone, because it crouches; that is a *result* of
losing the style reward. Joint and base angular velocities are not linearly separable by their means, but their
spread is 3–5× larger (p99 joint speed 26.6 vs 5.5 rad/s): the policy is jittery, which an MLP sees at once and which
explains the −1 right after RSI.

## c) The two extra features and IK artifacts
- **Base height + projected gravity are not the cause:** without them the states are still 99.8 % separable.
- **IK artifacts exist but are small:** in the MJCF stand pose the ankle_roll bodies are at 3.3 cm. In the reference
  the lower one is at 5.1 / 8.1 / 10.6 cm (p5 / p50 / p95), so the IK feet hover about 2 cm above where a standing
  robot's feet are, and the pelvis is 2 cm higher (0.81 vs 0.79 m). A physical robot cannot reproduce hovering feet,
  so this is a systematic gap of about one reference std in height-related features. It probably helps $D$ but it
  cannot explain the 30 cm crouch.

## d) Our settings vs the paper (Escontrela et al. 2022)
Source: the paper (arXiv HTML). The official code (`Alescontrela/AMP_for_hardware`) could not be read (the raw file
URLs returned 404), so values the paper does not state are marked "not stated".

| Setting | Paper | Ours (pilot) | Why ours |
|---|---|---|---|
| Policy std init | **0.25** | **1.0** | legged_gym default, not checked against the paper (my mistake) |
| Entropy coefficient | not stated | 0.01 | legged_gym default |
| Policy / D networks | [512, 256, 128] / [1024, 512] ELU | same | ADR 0001 |
| PPO | 5280 envs, 24 steps, 5 epochs, 6 mini-batches, adaptive LR, KL 0.01 | 4096 envs, 24 steps, 5 epochs, 4 mini-batches, adaptive, KL 0.01 | GPU budget |
| Training length | about 4 × 10⁹ steps | 2 × 10⁸ (pilot) | pilot |
| D learning rate, updates per iteration | not stated (Adam) | 1e-4, 2 epochs × 4 mini-batches | ADR 0001 proposal |
| Gradient penalty | $w_{gp} = 10$ on dataset samples | same | — |
| Replay buffer | not stated | 10⁶ | ADR 0001 |
| Style reward, weights | $\max[0, 1 - 0.25(D-1)^2]$, $w_s = 0.65$, $w_g = 0.35$ | same | — |
| Task reward | $w_v e^{-\lVert\cdot\rVert} + w_\omega e^{-\lvert\cdot\rvert}$, weights not stated | same with $\sigma = 0.25$ inside, $w_v = 1.5$, $w_\omega = 0.5$ | ADR 0001 decision |
| Control rate | 30 Hz | 50 Hz | same simulator settings as ReActor (fair comparison) |
| Commands | $v_x \in (-1, 2)$, $v_y \in (-0.3, 0.3)$, $\omega_z \in (-1.57, 1.57)$ | $(0, 1.2)$, $(-0.3, 0.3)$, $(-1, 1)$ | our data only cover forward walking ~1 m/s |
| Domain randomization | friction, mass, pushes, motor gains | none | sim-only comparison |
| Reference data | 4.5 s of dog mocap | 5.5 s, two human walks (IK, $p = 0$) | ADR 0001 |
| D features | joint pos/vel, base lin/ang vel (+ foot positions) | + hands, base height, projected gravity | ADR 0001 decision |
| RSI | yes | yes | — |
| Action scale / clip | not stated | 0.5 rad, ±5 | — |

## Most likely causes, ranked
1. **Exploration noise 4× the paper (std 1.0 vs 0.25), growing to 5.9 under the entropy bonus.** High confidence.
   Every policy state is jittery (joint speeds 5× the data), so $D$ separates them from the first iterations, and the
   style reward is never informative.
2. **$D$ too strong too early** (8 Adam steps at 1e-4 per iteration on 5.5 s of data; $D(\pi) \to -1$ by it 250),
   and $r_s$ is flat at 0 for $D \le -1$. High confidence that this happened, medium that $D$'s speed rather than
   cause 1 is the root.
3. **IK hovering feet / pelvis 2 cm high** give $D$ a constant cue the simulator cannot match. Medium-low.
4. Memorization of the small data set: not supported by (a). Low.
5. The extra features (height, gravity): not the cause, see (c). Low.

Next step: AMP ADR 0002 (Proposed) with the changes for the next pilot.

## Correction (2026-12-16): the authors' code changes the ranking
On 2026-12-16 the authors' code could be read at `escontra/AMP_for_hardware` (the repo moved). Details and sources are in
devlog `2026-12-16-paper-audit.md`. Three statements above were wrong or incomplete:

- **"std 1.0 vs paper 0.25, my mistake"** is the wrong framing. The authors also start at `init_noise_std = 1.0`
  (entropy 0.01, 4 mini-batches), but with `action_scale = 0.25`. The noise on the joint targets is therefore
  $1.0 \times 0.25 = 0.25$ rad, which matches the paper's "σ = 0.25". Ours is $1.0 \times 0.5 = 0.5$ rad: **2×, not 4×**.
- **Reward balance:** the authors compute $r = 0.7 \cdot 2\,r_s + 0.3\,r_g$ (`amp_reward_coef = 2`, lerp 0.3, $r_g$ max 2),
  so the style term can reach 1.4 and the task term 0.6. Ours is $0.65\,r_s + 0.35\,r_g$: style max 0.65, task max 0.70.
  Relative to style, our task term is about 2.5× the authors'.
- **The discriminator is regularized much more in their code.** Weight decay is 1e-3 on the trunk and 1e-1 on the
  output layer; ours has none. Their loss is $0.5(\text{MSE}_M + \text{MSE}_\pi) + 10\,\lVert\nabla D\rVert^2$, so the
  penalty-to-MSE ratio is 20. Ours ($\text{MSE}_M + \text{MSE}_\pi + 5\,\lVert\nabla D\rVert^2$) has a ratio of 5.
  They do run more D steps (20 per iteration, ours 8), in the same Adam as the policy (adaptive LR, ReLU).

Re-ranked likely causes of pilot 1:
1. **The discriminator is under-regularized.** There is no weight decay, especially the 0.1 on the output layer that
   keeps $D$ from saturating at ±1, and the gradient penalty is 4× weaker relative to the MSE. This explains why
   $D(\pi) \to -1$ by iteration ~250 and $r_s = 0$ for the rest of the run. High confidence that it matters;
   20 D steps in their code push the other way.
2. **The exploration noise on the targets is 2× the authors'** (0.5 vs 0.25 rad). It makes the policy states jittery
   from the start, so $D$ wins quickly. The growth of std to 5.9 is more likely a consequence: once $r_s = 0$, only the
   entropy bonus and the task term shape the std, and their code has no upper clamp either. Medium-high.
3. **The task term is ~2.5× too strong relative to style.** Once style is lost, the cheapest way to earn
   $r_g$ is a low, sliding crouch. This fits the crouch and the sliding, but not the circling. Medium.
4. **The task-reward shape is different.** Ours is $e^{-|e|/0.25}$, theirs $e^{-e^2/0.25}$: at an error of 0.25 m/s
   ours gives 0.37 and theirs 0.78. Ours is sharper near zero and flatter far away. Low-medium.
5. IK hover (2 cm), the extra projected-gravity feature, 50 Hz vs 30 Hz, and no domain randomization. Low.
   Memorization: still not supported.

The next pilot follows the authors' code wherever the paper is silent (AMP ADR 0002, rewritten 2026-12-16).
