# ADR 0007 · S2: G1 motion-tracking environment and PPO (paper Sec. 6) on the Mac

**Status:** accepted (2026-12-09), amended after run 1 (see end)

## Context
S2 trains the lower level: a policy $\pi_\phi(a_t \mid o_t, g_t)$ that makes the simulated G1 follow the reference
$g_t$ from S1a, with $p = 0$ fixed. The paper uses Isaac Sim with 4096 envs × 24 steps on an RTX 5090 for ~6 h.
Here: MuJoCo on the M1 CPU first, the same code later on Isaac Lab. PPO library is `rsl_rl` (decided, ADR 0006;
installed: `rsl-rl-lib` 6.1.0, which expects a batched `VecEnv` with TensorDict observations).
Phase 1 (`BasicRetargeting/`, ADR 0004/0005) taught us: squared-error rewards collapsed small-batch PPO, residual
actions and RSI made learning fast.

## Decision
Keep the paper's structure; deviate only where the Mac forces it, and list each deviation.

| Part | Paper (Sec. 6, Tab. 1/2) | S2 on the Mac | Why |
|---|---|---|---|
| Action | absolute joint PD setpoints (29) + root wrench $(f, \tau)$ with deadband $d = 0.1$ (eq. 19) | **same**; G1's position servos are the PD controllers | faithful |
| Observation | eq. 20: root height, projected gravity, root lin/ang vel, $q$, $\dot q$, $a_{t-1}$, $a_{t-2}$, $\psi_t$, plus $g_t$ | same, $g_t$ given as the 14 target frames (pos + 6D rot) in the robot's heading frame, current + next frame | faithful; how $g_t$ is encoded is not specified in the paper |
| Reward | Tab. 1: $-\ell$ squared errors (root xy 2, height 10, ori 2, lin/ang vel 0.5, bodies pos/ori 2), survival 20, torque/acc/action-rate/action-acc/wrench penalties | same terms and weights, computed in `core/reward.py` (torch, batched, reuses `core.reference` losses eqs. 15–16) | faithful; phase 1's exp kernel (ADR 0005) is the fallback if PPO collapses |
| Initialization | learned: root from source, joints ~ Gaussian around nominal, phase $\psi$ ramps 0 → 1 while reference is paused | **RSI from the S1b IK** at a random frame, $\psi = 1$ | learned init costs many samples; we have IK poses. Revert before S3 if needed (S3 filters data with $\psi < 1$) |
| Termination | torso position/orientation reward below a threshold | torso error > 0.5 m or > 1 rad (phase 1 values) | thresholds not given |
| Clips | full AMASS, adaptive sampling by failure rate | 07_01 walk first, then the 5 clips with failure-rate sampling | compute |
| Parallelism | 4096 envs × 24 steps | N = 32 MuJoCo envs in one process × 96 steps (≈ 3k samples/iter) | CPU; ceiling ≈ 3–5k env steps/s, multiprocessing if too slow |
| Network / PPO | MLP 3×512 ELU; Tab. 2 hyperparameters, adaptive LR | same (rsl_rl defaults set to Tab. 2), torch on CPU | faithful |

Files:
- `Reactor/core/reward.py` — Tab. 1 terms, torch, batched over envs (sim-agnostic).
- `Reactor/sim/mujoco/tracking_env.py` — rsl_rl `VecEnv`: N `MjData`, 50 Hz control, 10 × 2 ms physics substeps.
- `Reactor/train.py` — `OnPolicyRunner` config from Tab. 2, logs to `Reactor/outputs/s2_tracking/<run>/`.

Success for S2: on 07_01 the policy finishes the clip from frame 0 without falling, mean body error < 10 cm,
root wrench < 10 % of body weight on average, and Tab. 3 metrics measured exactly as for the S1b IK baseline.

## Consequences
- The env is the only MuJoCo-specific piece; porting = writing `sim/isaaclab/tracking_env.py` with the same
  observation/action layout, `core/reward.py` and `train.py` unchanged.
- RSI from IK means S2 depends on S1b output; the learned-init variant can be added later behind a flag.
- Training time on the M1 is unknown until measured; the first run is a short smoke test (a few minutes).

## Amendments after run 1 (2026-12-09)
Run 1 (`walk_0701`, faithful Tab. 1 reward, action std 0.5) learned to fall on purpose: the step reward was negative
(root ang. vel. −15.7, joint acc. −6.4, torque −3.3 vs survival +20, per second), so ending the episode paid more,
and episodes shrank to 4 steps. Two further deviations from the paper:
- step reward clipped at 0 (legged_gym `only_positive_rewards`), falling step gets 0;
- initial policy std 0.5 → 0.2 (joint noise ±0.1 rad instead of ±0.25 rad; less servo shaking).
Survival 20 → 40 was considered: equivalent to halving all penalties but not a guarantee. An exp kernel was rejected
because Sec. 4's gradient approximation assumes the policy maximizes exactly −ℓ.
