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
