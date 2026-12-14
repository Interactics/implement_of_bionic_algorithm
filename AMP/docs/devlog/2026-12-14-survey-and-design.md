# 2026-12-14 · Survey and design

Goal: prepare AMP (Escontrela et al. 2022, arXiv 2203.15103) in its own `AMP/` package on the workstation
(`ids-rima-01`). Survey and design only; no code, no GPU job. Result: [AMP ADR 0001](../adr/0001-amp-adversarial-motion-priors.md)
(*Proposed*).

## Survey
- **rsl_rl 6.1.0** (`~/venvs/reactor-isaac`): PPO, SAC, distillation, RND, symmetry. **No AMP or discriminator.**
  `OnPolicyRunner.iteration_callbacks` exists (ReActor uses it for TTSA), so AMP can be added without patching rsl_rl.
- **Isaac Lab 3.0.0** ships `isaaclab_tasks/contrib/humanoid_amp` (skrl-based, own MJCF humanoid). skrl is not
  installed; we only borrow the idea of an `amp_obs` history buffer in `extras`.
- **Reusable ReActor code:** `Reactor/sim/isaaclab/assets.py` (`g1_cfg()`, `mujoco_joint_table()`; 29-DoF Menagerie
  MJCF, implicit PD, self-collision on), `g1_tracking_env.py` (MJWarp sim cfg, dt 20 ms, quaternion helpers,
  `make_env()` with `RslRlVecEnvWrapper`), `Reactor/train.py` (`train_cfg()`), `Reactor/core/metrics.py`.
- **Motion data**
  - IK: `Reactor/outputs/s1b_ik/<clip>/ik.npz`: `qpos` (T, 36) = root pos 3 + quat wxyz 4 + 29 joints in MuJoCo order,
    `fps` 120 (60_01: 60), `z_nom`, `err_pos`/`err_rot` (T, 14).
  - Learned $p$ of a bilevel run: `Reactor/outputs/s2_tracking/<run>/p_latest.npz` (`pos`, `ori` (14, 3), `z`).
    No refined clip is stored on disk; it has to be made (IK on $g(p^*)$).
  - Policy rollouts: `Reactor/outputs/s4_isaac_rollouts/{S2rsi,S2psi,S3psi}/<clip>[_nowrench].npz`, `qpos` (T, 36) at
    dt 0.02 s; from runs before ReActor ADR 0012.
  - Clips: walks 02_01 (1.01 m/s, 343 frames) and 07_01 (1.17 m/s, 316); 05_02, 05_06, 60_01 slow or dance-like.
- **GPU** (19:40 UTC): RTX 5090, 12.6 / 32.6 GB, 98 % utilization, two ReActor runs (`adr12_lower`,
  `adr12_bilevel`). AMP training should wait for them.

## Design (summary of AMP ADR 0001)
- G1, 29 PD setpoints, no root wrench; velocity command $(v_x^*, v_y^*, \omega_z^*)$; RSI from the motion file.
- $r_g = w_v \exp(-\lVert v^*_{xy} - v_{xy}\rVert) + w_\omega \exp(-\lvert \omega^*_z - \omega_z\rvert)$,
  $r_s = \max[0, 1 - 0.25 (D(s,s') - 1)^2]$, $r = 0.35 r_g + 0.65 r_s$.
- Discriminator MLP [1024, 512] ELU on $(s, s')$, 76 features per state (joint pos/vel, base lin/ang vel, hand and foot
  positions); LSGAN loss with gradient penalty $w_{gp} = 10$ on reference samples; FIFO replay of policy pairs.
- Policy and critic MLP [512, 256, 128] ELU, rsl_rl PPO; reward mixing in a VecEnv wrapper, D update in an iteration
  callback.
- Data sources: (a) IK clips vs (b) ReActor-refined clips, exported to one format at 50 Hz.

## Evaluation (added the same day)
The user asked whether AMP uses the same evaluation metrics. Decision (user: "평가 지표 그러면 일단 같은거 써. 어차피 테스트할때는
같아야하니까."): yes, for now, because the test metrics must be the same. AMP ADR 0001 now has an *Evaluation* section:
- Primary, shared: `Reactor/core/metrics.py` penetration (ground and self), sliding, floating, fall rate, with the
  same thresholds.
- One robot-own contact mask for both sides; ReActor rollouts are re-scored with it for any shared table (only the
  rollout files are re-read; `Reactor/` code and its Tab. 3 numbers stay as they are). Floating is near 0 by
  construction with this mask.
- Body error vs $g(p)$: not defined for AMP.
- Secondary, AMP-only: command tracking error, mechanical cost of transport, a style score that does not depend on
  the dataset.

## Reframed: AMP as an independent baseline (added the same day)
User: "이 스레드의 목적은 AMP를 만드는거야. 왜냐하면 내가 AMP를 비교하는 데에 쓸거거든. 그러니 Reactor가 막 영향을 끼친다
그런거 하면 안돼." So AMP is a baseline to compare ReActor against, faithful to Escontrela et al. 2022:
- Data option (b) (ReActor-refined clips: IK on $g(p^*)$, bilevel rollouts) and the AMP(a)-vs-AMP(b) comparison are
  dropped. Data = the kinematic IK clips ($p = 0$) only, frozen as a copy under `AMP/outputs/motions/`.
- No ReActor method element in AMP training: no root wrench, no $\psi$ phase, no $p$ / TTSA, no ReActor reward or
  hyperparameters, no ReActor checkpoints.
- Shared with ReActor only the G1 model and the metric functions (same metrics at test time). Import read-only vs a
  pinned copy with hash check is open question 6; I recommend the pinned copy.
- The design summary above still lists (a) vs (b); it is superseded by this section.

## Docs
On the user's request the AMP ADR was moved out of the ReActor series (`docs/adr/0013`) into `AMP/docs/adr/0001`, with
its own devlog and changelog under `AMP/`, so the two projects' decisions don't mix.

## Next
Answers to the seven open questions in AMP ADR 0001, then implementation (CPU tests first, GPU after the ReActor runs).
