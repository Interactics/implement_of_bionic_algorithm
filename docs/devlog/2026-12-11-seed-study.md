# 2026-12-11 — Seed study (S2 lower level vs S3 bilevel, 5 seeds)

## Why
S2 vs S3 was decided on one run each; 05_06 already showed that one run can mislead (S3 finished it 2/8 times).
The question: is the S2/S3 difference larger than the seed-to-seed spread?

## Change
`train.py --seed N`: Isaac Lab sets `cfg.seed`, and `DirectRLEnv` seeds python, numpy, torch and warp at env init,
before rsl_rl builds the networks. Without `--seed` nothing changes (the old runs were unseeded). MJWarp is not
bit-deterministic, so the same seed does not reproduce a run exactly; it only makes the runs independent and labelled.
Smoke test: 512 envs, 3 it, `--ttsa --seed 2` → `Environment seed : 2`, trains (`is_smoke_seed`).

## Runs (started Fri 14:42 local)
Same setup as `is_s2_paper` / `is_s3_paper` (5 clips, `--init paper`, 4096 envs × 24 steps × 20000 it, S3 `--ttsa
--eta 1e-4`), physics unchanged (self-collision off, no grounded start) so the existing runs count as seed 1.

| tmux | runs (one after another) |
|---|---|
| `seed_a` | S2 seed 2, then seed 4 |
| `seed_b` | S2 seed 3, then seed 5 |
| `seed_c` | S3 seed 2, then seed 4 |
| `seed_d` | S3 seed 3, then seed 5 |

Launcher `Reactor/outputs/logs/seeds/slot.sh`, logs `Reactor/outputs/logs/seeds/<s2|s3>_seed<N>.log`.
4 runs in parallel: 2.15 s/it (S2), 2.36 s/it (S3), GPU 97 %, 12.8 GB → ≈ 12–13 h per batch, both batches ≈ Sat 17:00.

## Evaluation plan
Per seed: `play.py --full --log --no-video` on all 5 clips + `s4_isaac.py`; 05_06 repeated rollouts (success rate).
Report mean ± std over 5 seeds for S2 and S3, and the 10000-it checkpoint as a second budget point.

## Mid-run collapses = physics blow-ups (2026-12-12 02:10)
Reward drops (S2 seed 1 at 12944 it, S2 seed 3 at 11000, S3 seed 3 at 9758; S3 seed 2 at 5688 recovered fast) each
coincide with a NaN `/track/body_err_cm` and a value-loss spike (10^3 to 10^10, normal 0.01–0.02) in the same
iteration. One env's MJWarp state diverges; `_get_dones` only flags non-finite **body positions**, so steps with huge
but finite velocities reach the observations, corrupt the rsl_rl observation normalizer (cumulative mean/var, slow to
recover) and the value function. NaN events: 1–8 per run; only some hit the batch hard enough to collapse.
Proposed fix for the next runs (ADR after the seed study): fail+reset on non-finite or extreme joint/root velocities,
`nan_to_num` + clip observations; find why the sim diverges (contact overflow? T-pose start through the floor?).
Also: the adaptive LR sits at its 1e-5 floor for 78–93 % of each run.
Dashboard: `Reactor/outputs/logs/seeds/dashboard/` (export.py inlines data into template.html → private artifact,
refreshed hourly by the Claude session).

## Results (2026-12-12 16:40)
All 10 runs reached 20000 it (S2 seeds 4/5 at ~15:00, S3 at ~16:15). S4 on Isaac Lab rollouts of `model_19999`
(S3 with `p_19950.npz`), `play.py --init paper --full --log --no-video`, 3 rollouts per seed and clip (MJWarp is not
deterministic), `s4_isaac.py` per rollout set; per seed = mean over rollouts then clips; cells mean ± std over 5 seeds
[95 % bootstrap CI]. Full table: `Reactor/outputs/s4_seeds/summary.md`.

| Metric | S2 lower level | S3 bilevel |
|---|---|---|
| Survived [%] | 96.7 ± 6.7 [90.8, 99.7] | 84.9 ± 1.3 [83.9, 85.9] |
| Body error vs $g(0)$ [cm] | 8.8 ± 1.0 [8.0, 9.7] | 11.4 ± 1.6 [10.3, 12.9] |
| Root force [% bw] | 0.9 ± 0.6 | 2.4 ± 1.0 |
| Root torque [Nm] | 10.1 ± 2.8 | 16.9 ± 5.5 |
| Foot sliding [cm/s] | 14.8 ± 4.5 | 18.6 ± 3.2 |
| Ground pen. [% time] | 0.5 ± 0.1 | 1.1 ± 1.0 |
| Self pen. [% time] | 2.7 ± 1.3 | 7.1 ± 4.6 |

05_06 finished: S2 12/15 rollouts (seed 5: 0/3), S3 0/15; every other clip 15/15 for both. Welch t over seeds:
survival p = 0.015, body error p = 0.020. S3 is worse on every clip's body error (also outside 05_06: +0.8 to +2 cm).
**Conclusion:** with this implementation and budget the bilevel TTSA (S3) does not reproduce the paper's gain; it is
worse than the lower level alone on fidelity, helper wrench, sliding and penetration, and the gap is larger than the
seed spread. Caveat: body error is against $g(0)$ (source fidelity); S3 tracks its own $g(p)$, which moved the arms
5–8 cm (seed 1), so part of the gap is by construction, but the physics metrics (wrench, sliding, penetration) are
target-independent and also favour S2. Physics blow-ups (above) hit both methods and are not the cause.
No-wrench check (helper wrench zeroed once $\psi = 1$, 1 rollout per seed and clip): all 50 rollouts fall; survived
S2 30.0 ± 8.1 %, S3 21.4 ± 5.8 %, median tracked time 1.2 / 1.0 s. Report (Claude doc):
https://claude.ai/artifact/To4AAm7XtBMH9EAJXX1wiu

## Code check after the study (2026-12-12 20:45)
1. **Normalizer corruption confounds S2 vs S3.** Final checkpoints' rsl_rl obs-normalizer std (normal 0.3–3): dims with
   std > 10 — S2 seeds 1–5: 1, 0, 24, 0, 11; S3 seeds 1–5: 8, 35, 146, 27, 10 (max 2e5, S3 seed 3). These inputs
   (joint/root velocities, then actions a1/a2 fed back) are effectively erased for the rest of training (cumulative
   mean/var). Correlation of corrupted-dim count with final body error over the 10 runs: 0.86. The two clean runs
   (S2 seeds 2, 4) are the best; every S3 seed is corrupted. So the S2 > S3 result is not a clean test of TTSA.
2. **Actions are not clipped** (`RslRlVecEnvWrapper(env)`, clip_actions None): wrench unbounded (1 unit = 163 N / 50 Nm)
   and raw actions re-enter the observation as a1/a2.
3. **S3's p puts the feet under the floor.** All seeds learn p_z = −2.0 … −3.2 cm (+ foot offsets up to 6.6 cm);
   with seed 4's p the lower-foot target is up to 2.7 cm below its standing height on 4–44 % of frames per clip
   (g(0): never). The upper level follows the robot's lower pelvis and drags the feet along (z_nom is fixed at p = 0).
4. **Adaptive LR sits at the 1e-5 floor from iteration 0** for 82–93 % of iterations, clean runs too (policy std
   0.2 → 0.05), so training runs at a near-fixed tiny LR; S2 seed 1 reward still rose 73 → 91 between 13k and 20k.
5. Known: self-collision off; failure only on non-finite positions; projection radius 0.5 is effectively no bound.
Proposed order: fix 1–3 (fail on non-finite/extreme velocities, nan_to_num + clip obs, clip actions, keep the lowest
foot target on the floor for any p), check 4, then rerun S2/S3 × 5 seeds. ADR before the change.
→ Done: ADR 0011 and retraining in devlog 2026-12-12-training-fixes (item 3 re-measured there with a 0.5 cm threshold:
17–68 % of frames).
