# 2026-12-12 — Training fixes (ADR 0011) and S2/S3 retraining

## Why
The code check after the seed study (devlog 2026-12-11-seed-study, last section) found that the S2 > S3 result is
confounded: physics blow-ups had corrupted the observation normalizer in 8 of 10 runs (all S3 seeds), actions were
unbounded, and S3's learned $p$ put the foot targets under the floor. The user approved fixing items 1–3, checking
item 4 (learning rate) and rerunning S2/S3 with 5 seeds each ("그래 진행하고 어떻게 작업한건지 작성해놔.").

## How the work was done
1. **ADR first** (`docs/adr/0011-training-robustness-and-foot-floor.md`), then code, as the working rules ask.
2. **Thresholds from data, not guesses.** Before fixing the limits I measured the peaks in all 200 S4 rollouts of the
   seed study (`Reactor/outputs/s4_seeds/rep*/S*_seed*/*.npz`: logged wrench and qpos, 50 Hz, falls included).
   Velocities by finite differences of qpos (underestimate peaks inside a 20 ms step):

   | Quantity | median of per-rollout max | 99th pct | max | new limit |
   |---|---|---|---|---|
   | joint $|\dot q|$ [rad/s] | 17.4 | 27.1 | 27.8 | 100 (fail) |
   | root $|v|$ [m/s] | 1.5 | 2.6 | 2.8 | 20 (fail) |
   | root $|\omega|$ [rad/s] | 2.8 | 16.3 | 18.3 | 50 (fail) |
   | wrench torque, one axis [Nm] | 47 | 150 | 267 | 295 (action ±6) |

   The first draft of the ADR had a wrench clip of ±3 (145 Nm); the measurement showed 3 rollouts above 145 Nm, so the
   clip became ±6, a bound that changes nothing seen so far. Force peaks stayed below action 1.7.
3. **Foot floor check with a real p.** With S3 seed 4's `p_19950.npz` ($p_z$ = −2.36 cm), lower-foot target vs its
   standing height, old rule ($z_\text{nom}$ at $p = 0$, plus $p_z$) and new rule ($z_\text{nom}(p)$, $p_z$ projected
   to $\ge 0$):

   | Clip | $z_\text{nom}(0)$ | $z_\text{nom}(p)$ | old: lowest | old: frames < −0.5 cm | new: lowest |
   |---|---|---|---|---|---|
   | 07_01 | 5.79 cm | 6.09 cm | −2.66 cm | 17 % | 0.00 cm |
   | 02_01 | 3.96 | 3.29 | −1.69 | 17 % | 0.00 |
   | 05_02 | 4.55 | 4.84 | −2.66 | 68 % | 0.00 |
   | 05_06 | 3.10 | 3.30 | −2.56 | 44 % | 0.00 |
   | 60_01 | 2.86 | 2.97 | −2.47 | 20 % | 0.00 |

   (The code-check note said "4–44 %" with a different threshold; this table replaces it.)
4. **Checks:** `python -m Reactor.core.reference` (new test 5: random $p$ offsets, $z_\text{nom}(p)$ keeps the lowest
   foot exactly on its standing height; `project(..., z_min=0)`), `core.upper`, `core.reward`, the MuJoCo env smoke test
   (`python -m Reactor.sim.mujoco.tracking_env`: obs 391, runs), all pass.
5. **Isaac Lab smoke test:** 512 envs × 24 steps × 40 it, S3 (`--ttsa`), `--seed 1 --save-every 20`, run dir in the
   session scratchpad (not in the repo). Runs without errors at 37k steps/s; `/track/blowups` logged (0 in 40 it);
   `Upper/p_z_cm` stays 0 (the gradient pushes it down, the projection holds it); `Upper/z_nom_cm_mean` moves
   4.04 → 3.48 cm as $p$ moves; `p_latest.npz` written with `it = 39`, next to the final `model_39.pt`.
6. **Item 4, learning rate:** the smoke run's `Optimizer/learning_rate` is already 1e-5 after iteration 0 (one
   iteration = 5 epochs × 4 mini-batches; each mini-batch with KL > 2 × 0.009 divides the LR by 1.5, and
   $1\text{e-}3 / 1.5^{20} < 1\text{e-}5$). Same as in the seed study. Left unchanged (paper Tab. 2 values), noted in
   the ADR as a likely reason for slow late training.

## Changes
| File | Change |
|---|---|
| `sim/mujoco/tracking_env.py` | constants `ACT_CLIP = (10, 6)`, `OBS_CLIP = 100`, `RUNAWAY = (100 rad/s, 20 m/s, 50 rad/s)`; `runaway()`; actions clipped, obs `nan_to_num` + clip, runaway → failed, logs over non-blown-up envs + `/track/blowups`; `set_params` recomputes `z_nom(p)` (clip dict gets `h_feet`) |
| `sim/isaaclab/g1_tracking_env.py` | the same, on the GPU: clip in `_pre_physics_step`, `self.bad` in `_get_dones` (joint vel, root lin/ang vel, positions), obs clip in `_get_observations`, `set_params` recomputes `z_nom(p)` |
| `core/reference.py` | `vertical(..., p=None)`: $z_\text{nom}$ for the given offsets; `project(..., z_min=None)`; self-check test 5 |
| `sim/mujoco/g1.py` | `build_reference` passes `p` to `vertical` |
| `core/upper.py` | docstring: `z_nom` is held constant in the gradient (non-smooth min over frames) |
| `train.py` | TTSA projects with `z_min=0`; logs `Upper/z_nom_cm_mean`; `--save-every N` (default 50); `p_latest.npz` every iteration |

## Runs (started Sat 2026-12-12 20:50 local)
Same setup as the seed study (5 clips, `--init paper`, 4096 envs × 24 steps × 20000 it, S3 `--ttsa --eta 1e-4`),
`--save-every 250` (the disk is 95 % full: a run with 50 was 6.7 GB). Five in parallel, S2 and S3 interleaved so that
a stopped batch still leaves seeds of both:

| tmux | runs (one after another) |
|---|---|
| `fix_a` | S2 seed 1, then S3 seed 1 |
| `fix_b` | S3 seed 2, then S2 seed 2 |
| `fix_c` | S2 seed 3, then S3 seed 3 |
| `fix_d` | S3 seed 4, then S2 seed 4 |
| `fix_e` | S2 seed 5, then S3 seed 5 |

Launcher `Reactor/outputs/logs/fix/slot.sh`, logs `Reactor/outputs/logs/fix/<s2|s3>_seed<N>.log`, runs
`Reactor/outputs/s2_tracking/is_{s2,s3}_fix_seed<N>/`.
5 runs in parallel: 2.9 s/it (S2), 3.1 s/it (S3), GPU 97 %, 16.0 GB → ≈ 16–17 h per batch: first batch ≈ Sun 13:30,
second ≈ Mon 06:30 local (into the weekday, when the GPU is shared).

**Changed at 21:00 (user: "그러면 그냥 2개만 하고 피드백을 보는게 낫지 않니"):** pilot first. Stopped `fix_c`, `fix_d`,
`fix_e` (S2 seeds 3, 5 and S3 seed 4 at it ≈ 170–190; their partial run folders are kept, to be deleted or renamed
before a relaunch). Left running: S2 seed 1 (`fix_a`) and S3 seed 2 (`fix_b`) at 1.19 s/it each (GPU 97 %, 6.5 GB),
so the same total throughput as five at once (≈ 1.7 it/s), done ≈ Sun 03:40 local; S4 on both right after. The two
slots then go on with S3 seed 1 and S2 seed 2 unless the pilot shows a problem.

## Next
S4 as in the seed study (`model_19999` + `p_latest.npz` for S3, 3 rollouts per seed and clip), compare with the old
table, and count the normalizer dims with std > 10 in the new checkpoints (should be 0 everywhere).

## Pilot result (Sun 2026-12-13 ≈ 04:20 local)
Both pilot runs reached 20000 it (S2 03:25, S3 ≈ 03:55). S4 as in the seed study: `Reactor/outputs/logs/fix/eval.sh`
(`model_19999`, S3 with `p_latest.npz`), 3 rollouts per clip, `s4_isaac.py` → `Reactor/outputs/s4_fix/table_rep{1,2,3}/`.
Per run: mean over rollouts, then clips. "old" = the same seed from the seed study (old code).

| Metric | S2 seed 1 new | S2 seed 1 old | S3 seed 2 new | S3 seed 2 old | old 5-seed mean S2 / S3 |
|---|---|---|---|---|---|
| Survived [%] | 99.7 | 99.7 | **99.7** | 84.9 | 96.7 / 84.9 |
| Body error vs $g(0)$ [cm] | 8.3 | 8.1 | **8.2** | 11.8 | 8.8 / 11.4 |
| Root force [% bw] | 0.99 | 0.59 | **0.48** | 3.34 | 0.94 / 2.38 |
| Root torque [Nm] | 8.6 | 9.2 | **8.4** | 16.4 | 10.1 / 16.9 |
| Foot sliding [cm/s] | 15.7 | 11.8 | **11.9** | 18.8 | 14.8 / 18.6 |
| Floating [cm] | 0.73 | 0.35 | 0.36 | 0.71 | 0.62 / 0.71 |
| Ground pen. [% time] | 1.02 | 0.49 | 0.63 | 1.48 | 0.51 / 1.14 |
| Self pen. [% time] | 1.6 | 2.3 | 4.5 | 14.1 | 2.7 / 7.1 |

Per clip body error new S2 / new S3 (old S3 seed 2): 07_01 8.0 / 8.2 (10.4), 02_01 8.7 / 8.4 (9.9), 05_02 7.4 / 7.7
(9.0), 05_06 9.5 / 9.1 (17.5), 60_01 7.9 / 7.8 (12.1). **05_06 finished 3/3 for both** (old S3 seed 2: 0/3).

Training: obs-normalizer dims with std > 10 at it 19999: 0 / 0 (max 2.6); value loss max 0.79 / 0.87 (old S3 seed 2:
5e6). Blow-up resets ≈ 39.6k (S2) / 12.6k (S3) envs over 20000 it (≈ 2 / 0.6 per iteration of 98k env-steps).
LR at its 1e-5 floor 93 % of iterations in both (unchanged). S3: $p_z$ held at 0 the whole run, $z_\text{nom}$ mean
3.7 → 4.9 cm, $p_\text{pos}$ mean shift 4.2 cm, upper loss 29 → 1.6.

**Reading:** S2 seed 1 hardly changed (its old run had only 1 corrupted dim, from it 12950). S3 changed a lot: with a
clean normalizer and feet on the floor it now matches S2 on fidelity and beats the old S3 on every metric, so most of
the S2 > S3 gap of the seed study came from the training bugs, not from TTSA itself. One seed each, so no S2 vs S3
claim yet. The S3 self-penetration (4.5 %) is still above S2 (1.6 %); self-collision is off in the Isaac asset.
Slots `fix_a` / `fix_b` went on with S3 seed 1 and S2 seed 2 (started ≈ 03:25 / 03:55, ≈ 7 h each).

## Second batch (S3 seed 1, S2 seed 2) and +10000 it (Sun 2026-12-13)
S4 like the pilot (3 rollouts per clip). All 4 fixed runs finish every clip in every rollout (survived 99.7 %, the
missing 0.3 % is the last frames). Body error vs $g(0)$: S2 seeds 1, 2 = 8.30, 8.28 cm; S3 seeds 1, 2 = 8.44, 8.24 cm
(old code: S2 8.12, 8.35; S3 10.69, 11.78). Root force % bw: S2 0.99, 0.44; S3 1.42, 0.48. Sliding cm/s: S2 15.7,
12.4; S3 14.3, 11.9. Self pen. % time: S2 1.6, 5.0; S3 1.0, 4.5. With two seeds per method S2 and S3 are equal within
the spread; the old 2-seed S3 numbers were 11.2 cm and 86 % survived.

User chose to continue training ("1번 해보자"): the pilots had not levelled off at 20000 it (last 5000 it: S2 reward
82 → 93, body error 9.5 → 9.0 cm; S3 94 → 97, 8.9 → 8.2 cm). `train.py --params p.npz` (new) restores the S3 upper
level's p on resume; `Reactor/outputs/logs/fix/resume.sh <s2|s3> <seed>` runs +10000 it from `model_19999` into
`is_<kind>_fix_seed<N>_30k` (tmux `res_s2`, `res_s3`, 1.13 / 1.19 s/it, started 12:28, done ≈ 15:45 local).

## Disk cleanup (Sun 2026-12-13 14:40, user: "ws 안에 만들어놓은 이제는 필요없는 중간 결과들 지워버려")
Deleted in `Reactor/outputs/s2_tracking/`: every checkpoint not at a multiple of 1000 it and not the last one, in all
finished runs (4595 files, 81 GB); kept `model_0, 1000, …, 19000` + the final model, all `p_*.npz`, TensorBoard events
and videos. Deleted whole: the stopped partial runs `is_s2_fix_seed3/5`, `is_s3_fix_seed4`, the smoke runs
`is_smoke*`. Not touched: the running `*_30k` runs, logs, S4 outputs. `s2_tracking` 83 → 7.1 GB; disk free 94 → 170 GB.

## 20k vs 30k (resumed) — Sun 2026-12-13 ≈ 16:40
S4 of `model_29999` (S3 with its `p_latest.npz`), 3 rollouts per clip → `Reactor/outputs/s4_fix30k/`. No falls.

| Metric | S2 seed 1: 20k → 30k | S3 seed 2: 20k → 30k |
|---|---|---|
| Body error vs $g(0)$ [cm] | 8.30 → 8.30 | 8.24 → 8.05 |
| Root force [% bw] | 0.99 → 0.61 | 0.48 → 0.63 |
| Root torque [Nm] | 8.6 → 8.5 | 8.4 → 7.4 |
| Foot sliding [cm/s] | 15.7 → 13.8 | 11.9 → 12.5 |
| Ground pen. [% time] | 1.02 → 0.66 | 0.63 → 0.70 |
| Self pen. [% time] | 1.6 → 0.7 | 4.5 → 0.7 |

Per clip, S2 moved effort from walks to dances (07_01 8.0 → 9.1, 02_01 8.7 → 10.6, 05_06 9.5 → 7.1, 60_01 7.9 → 7.1 cm),
which fits the reset of the adaptive clip sampler on resume (uniform again, so more dance practice). S3 changed by
≤ 0.4 cm per clip (rollout spread 0.1–0.3 cm). **Reading:** fidelity has plateaued at ≈ 8.0–8.3 cm; the extra 10k it
mainly lowered penetration and wrench. The 40k from-scratch runs (`is_{s2,s3}_fix_seed{1,2}_40k`, started 15:51,
≈ Mon 05:00) check this without the resume artefact.

## 40k from scratch — Mon 2026-12-14 ≈ 05:00
`is_s2_fix_seed1_40k`, `is_s3_fix_seed2_40k` (same setup as the pilots, `--iters 40000 --save-every 500`, started Sun
15:51, ≈ 1.14 / 1.22 s/it) both finished. S4 of `model_39999` (S3 with its `p_latest.npz`), 3 rollouts per clip
(`Reactor/outputs/logs/fix/eval40k.sh` → `Reactor/outputs/s4_fix40k/`). No falls, every clip 3/3.

| Metric | S2 seed 1: 20k → 30k res. → 40k | S3 seed 2: 20k → 30k res. → 40k | IK |
|---|---|---|---|
| Body error vs $g(0)$ [cm] | 8.30 → 8.30 → **7.38** | 8.24 → 8.05 → **7.66** | 4.56 |
| Root force [% bw] | 0.99 → 0.61 → 0.24 | 0.48 → 0.63 → 0.25 | 0 |
| Root torque [Nm] | 8.6 → 8.5 → 6.3 | 8.4 → 7.4 → 5.8 | 0 |
| Foot sliding [cm/s] | 15.7 → 13.8 → 11.6 | 11.9 → 12.5 → 11.1 | 12.2 |
| Floating [cm] | 0.73 → 0.49 → 0.40 | 0.36 → 0.36 → 0.55 | 2.31 |
| Ground pen. [% time] | 1.02 → 0.66 → 0.66 | 0.63 → 0.70 → 0.42 | 5.2 |
| Self pen. [% time] | 1.6 → 0.7 → 2.5 | 4.5 → 0.7 → 1.9 | 10.4 |

**Reading:** the 30k "plateau" was mostly the resume artefact (sampler reset); one 40k schedule from scratch lowers
body error by ≈ 0.4–0.9 cm and halves the helper wrench, and both policies now slide less than the IK reference.
S2 vs S3 is still within seed spread (1 seed each). Dashboard gets a "fixed · 40k scratch" column (`new40`).

## Code review — Mon 2026-12-14 (user: "코드 검사 다시해볼래? 문제 있는거 찾아보고")
Re-read `core/*`, both envs, `train.py`, `play.py`, `s4_isaac.py`, `eval_tracking.py`, `ik.py`; all self-checks pass.
No code changed; findings (fixes wait for the user's go):

1. **S3 common-mode removal is done in the wrong frame** (`train.py` `ttsa`, `p["pos"] -= p["pos"].mean(0)`). The
   comment says the nominal body frames are within 16° of world; with the T-pose nominal the six arm frames are rotated
   90–115.5° (legs/trunk 0–10°). The local mean is 0, but the world-frame common shift of the 40k S3 run's p is
   (−1.4, −0.3, +2.3) cm, so the drift the ADR 0008 amendment was meant to remove is still there, and the centering
   mixes arm axes with leg axes. Fix: centre $R_t^b p^b_\text{pos}$ (world at nominal), rotate back.
2. **Sliding/floating of the IK baseline is measured at the clip rate (120/60 Hz), the policies at 50 Hz.** IK sliding
   resampled to 50 Hz: 11.79 cm/s (table: 12.24). So "40k policies slide less than IK" (11.6 / 11.1) is "about equal".
3. **Paper init, ψ < 1:** the reference pose is paused but `g_now["v"], ["w"]` are the moving clip's root velocities
   (walks ≈ 1.2 m/s) and the root velocity terms are not scaled by ψ, so the policy is rewarded for moving while the
   position target stands still. Small (≤ 0.7 of 20 per step, 1 s of 11 s).
4. **Seeding gaps:** MuJoCo path `--seed` does not reach the env's own `rng` (always 0); Isaac `take_batch` subsamples D
   with an unseeded generator, so S3 is not reproducible per seed.
5. **Adaptive clip sampler** uses cumulative counts since iteration 0 (reacts ever more slowly; reset on resume).
6. `s4_isaac` reports body error only against $g(0)$; S3's learned offsets (2–8 cm per body) count as error there. A
   second column against $g(p)$ (as `eval_tracking` has) would separate tracking quality from retargeting change.
7. $p_z$ sits at its lower bound 0 in the 40k S3 run (ADR 0011 by design; other runs not checked): the z DoF is inactive there.

## Paper vs code — Mon 2026-12-14 (user: "논문을 읽고 코드 검사해본거 맞지?")
The review above did not re-read the paper; this pass did (all 11 pages against the code). No code changed.

**Matches:** eqs. 8–13 (`core/reference.py`), eq. 14 radii 0.5, eqs. 15–17 with $w_x = 10$, $w_R = 1$ (`upper.py`),
every Tab. 1 weight incl. the ψ factors and L1 wrench terms (`reward.py`), every Tab. 2 PPO value (`train.py`), eq. 19
deadband $d = 0.1$, eq. 20 observation, ψ init / paused reference / ψ < 1 left out of D, failure-rate clip sampling,
Tab. 3 metric definitions (`metrics.py`, `probe`).

**Differences:**
1. **No warm start of the lower level.** Paper Fig. 6 marks "Warmstart" at ≈ 1000 iterations; the parameter update
   rate is drawn only after it. Ours updates p from iteration 0, when the policy cannot track yet (upper loss 30 →
   9.5 over the first 1000 it): $|p_\text{pos}|$ mean reaches 4.2 cm by it 1000 and then stays at ≈ 4.0–4.1 cm to
   it 40000. Most of the learned position offset was fitted to an untrained policy.
2. **Self-collision is off in the Isaac asset** (`assets.py`, known since 12-11). The paper's zero self-penetration
   comes from simulating it ("explicitly accounting for contact dynamics").
3. **Reference contact for sliding/floating:** paper estimates it following Shimada et al. 2020; ours is height < 5 cm
   and speed < 30 cm/s, which admits moving feet. Paper Tab. 4 G1 sliding: 0.17 (ReActor), 1.25 / 2.00 (baselines)
   cm/s; ours ≈ 11–12 for IK and policies alike. Not comparable with the paper as is.
4. **Not in the paper (ours):** common-mode removal of $p_\text{pos}$ (and wrong frame, see review item 1),
   $p_z \ge 0$ with $z_\text{nom}(p)$ (paper: $|p_z| \le \delta_z$, $z_\text{nom}$ precomputed), reward clipped at 0
   and × DT, $\eta = 10^{-4}$ (paper gives no η).
5. **How the paper shows the bilevel gain (Fig. 6):** tracking reward ≈ 19.6 vs 19.0 and upper loss $\mathcal L$
   ≈ 0.2 vs 0.45, i.e. error against the adapted reference $g(p)$; we only report error against $g(0)$.
6. Scope: 5 CMU clips (paper: filtered AMASS), no downstream-RL evaluation (Tab. 4 right), no twist-swing.

## Decisions and ADR 0012 draft — Mon 2026-12-14 ≈ 19:20
User: budget back to the paper's 20000 iterations ("일단 논문으로 하자 20K으로 설정하자"); wording "lower level" /
"bilevel" in place of S2 / S3 in replies and on the dashboard (run directories and code keep their names).
`docs/adr/0012-paper-alignment-warmstart-centering-self-collision.md` written as **proposed**: warm start, world-frame
common-mode removal, self-collision after a smoke test, ψ < 1 velocity targets, seeding, evaluation against $g(p)$.
Waiting for the user's go before any code change.
