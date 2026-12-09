# 2026-12-09 — S2: PPO tracking of $g_t$ on G1 (rsl_rl, MuJoCo, p = 0)

**Blocks changed:** new C4 Reward (`Reactor/core/reward.py`), R4 Tracking env (`sim/mujoco/tracking_env.py`), training/eval (`Reactor/train.py`, `sim/mujoco/eval_tracking.py`). Design: [ADR 0007](../adr/0007-s2-g1-tracking-env.md).

## Big picture
The lower level of the bilevel problem: a policy $\pi_\phi(a_t \mid o_t, g_t)$ drives the simulated G1 so that its 14 body frames follow the reference $g_t$ (S1a, $p = 0$). Unlike the IK baseline (S1b), contacts, gravity, torque limits and self-collision are real, so artifacts like penetration and floating can't appear for free.

$$\phi^* = \arg\max_\phi\; \mathbb{E}\Big[\sum_t \gamma^t r_t\Big],\qquad r_t = \max\big(0,\ r^\text{track}_t + r^\text{reg}_t\big)\,\Delta t$$
with $r^\text{track} = -\ell(g_t - s_t) + 20$ (Tab. 1 weights) and torque / acceleration / action-rate / root-wrench penalties.

## What
- **Action (35):** 29 absolute joint setpoints for G1's kp = 500 position servos ($q_\text{stand} + 0.5a$) + root wrench $(f, \tau)$ with deadband 0.1 (eq. 19), up to half body weight / 50 Nm.
- **Observation (391):** eq. 20 (root height, gravity in body frame, root velocities, $q$, $\dot q$, $a_{t-1}$, $a_{t-2}$, $\psi = 1$) + 14 target frames at $t{+}1$ and $t{+}10$ steps (position + 6D rotation in the heading frame).
- **Start:** random frame of the clip, pose and velocity from the S1b IK (RSI). **Termination:** torso > 0.5 m or > 1 rad off.
- **PPO:** rsl_rl 6.1.0, Tab. 2 hyperparameters, MLP 3×512 ELU, 32 envs × 96 steps, 2.2 s/iteration on the M1 (MuJoCo 2 ms × 10 substeps = 50 Hz control).

## Run 1 failed: the policy learned to fall
Faithful reward, action std 0.5. Per second at iteration 300: root ang. vel. −15.7, joint acc. −6.4, body ori. −5.6, torque −3.3, survival +20 → step reward < 0, so ending early pays. Episodes shrank to 4 steps. Root cause: action noise ±0.25 rad made the stiff servos shake the whole body. Fix (run 2): clip the step reward at 0, initial std 0.2.

## Run 2 result (07_01 walk, 1000 iterations, 37 min)
Evaluated from frame 0, deterministic policy, same Tab. 3 code as S1b:

| | Policy (it 950) | IK baseline (S1b) |
|---|---|---|
| Finished clip | yes (2.62 / 2.63 s) | – |
| Body pos. error | 9.0 cm | 4.3 cm |
| Root force | 9.2 % of weight | – |
| Ground penetration | 0 % | 0 % |
| Self-penetration | **0 %** | 10 % / 1.5 cm |
| Foot sliding | 17.2 cm/s | 12.3 cm/s |
| Foot floating | **0.2 cm** | 3.4 cm |

![S2 07_01](media/2026-12-09-s2-07_01-strip.png)

S2 success criteria (ADR 0007) met: finishes, error < 10 cm, wrench < 10 % of weight.

## Findings
- **Physics removes the IK artifacts** (self-collision, floating) at the cost of tracking accuracy (9 vs 4.3 cm) and more sliding. This is the trade-off S3 is supposed to improve by adapting $p$.
- **Checkpoints are unstable near the clip end**: it 750–950 finish, it 600–700 and the final it 999 fall around 2.3–2.5 s. The last 0.5 s is never a start frame, so it is seen least. Pick checkpoints by evaluation, not by the last one; longer training / more clips should help.
- `reward/survival` in TensorBoard was always 20 (logged before the fall mask), removed from the log.
