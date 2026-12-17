# 2026-12-14 · ADR 0012: evaluation against $g(p)$, warm start, world-frame centering, self-collision

Follows `2026-12-12-training-fixes.md` (sections "Code review" and "Paper vs code"). User's go: "A 먼저 수행하고 B, C, D
를 돌려." Budget: the paper's 20000 iterations ("일단 논문으로 하자 20K으로 설정하자"). Wording from now on: **lower
level** (RL only, $p = 0$; runs `is_s2_*`) and **bilevel** (TTSA; runs `is_s3_*`).

## A. Evaluation (no retraining)
- `core/metrics.py`: `reference_contact(..., flat=True)` / `strict_contact` (ankle and toe low and < 10 cm/s);
  `table(..., strict)` adds `slide_strict_cm_s`, `float_strict_cm`.
- `s4_isaac.py`: body error against $g(p)$ (`body_p_cm`) and upper loss $\mathcal L$ (eq. 17, `upper_L`); $p$ from the
  rollout file (`play.py --params` now stores it) or `--params NAME=p.npz`; IK resampled to 50 Hz
  (`ik_metrics(rate=)`). `s4_compare.py`: new columns, 2 decimals.
- Why the old sliding number is large for everything: on "contact" frames of the old definition the source's own
  ankle moves at 17–21 cm/s in the walks (heel-off). Not a tracking fault.
- Tables of the stored rollouts recomputed (`Reactor/outputs/s4_fix{,30k,40k}/table_rep*`, mean of 3 rollouts × 5 clips):

| | IK | lower 20k (s1) | bilevel 20k (s2) | lower 30k res. | bilevel 30k res. | lower 40k | bilevel 40k |
|---|---|---|---|---|---|---|---|
| Body error vs $g(0)$ [cm] | 4.56 | 8.30 | 8.24 | 8.30 | 8.05 | 7.38 | 7.66 |
| Body error vs $g(p)$ [cm] | 4.56 | 8.30 | 7.36 | 8.30 | 7.00 | 7.38 | 6.78 |
| Upper loss $\mathcal L$ | 0.89 | 1.98 | 1.49 | 1.92 | 1.39 | 1.57 | 1.23 |
| Sliding, old contact [cm/s] | 11.79 | 15.68 | 11.89 | 13.76 | 12.48 | 11.56 | 11.09 |
| Sliding, flat-foot contact [cm/s] | 6.10 | 5.41 | 4.90 | 4.82 | 5.72 | 4.29 | 3.77 |
| Floating, flat-foot contact [cm] | 1.94 | 0.02 | 0.02 | 0.01 | 0.05 | 0.01 | 0.01 |

  **Reading:** measured the paper's way (against the reference each policy was trained on), the bilevel runs are
  better in every budget: $\mathcal L$ 22–28 % lower, body error 0.6–1.3 cm lower. Against $g(0)$ they are equal. The
  second 20k pair agrees (lower seed 2: 8.28 cm, bilevel seed 1: 7.77 cm vs $g(p)$). Still 1–2 seeds, and these
  bilevel runs have the upper-level problems below, so this is the "before ADR 0012" baseline.

## B, C, D. Training changes
- `train.py`: `--warmstart N` (default 1000): no update of $p$ before iteration N; `--upper-log`: lower-level run logs
  the same `Upper/loss`; common-mode removal via `core/reference.remove_common` (world at nominal). MuJoCo path passes
  `--seed` to the env.
- `g1_tracking_env.py`: batch subsample seeded from `cfg.seed`; root $v, \omega$ targets are 0 while ψ < 1.
- `assets.py`: `self_collision=True`; USD re-converted (`Reactor/outputs/isaaclab/usd/g1_2`).
- Checks: all `core` self-checks (new: test 6 in `reference.py`, strict contact in `metrics.py`), MuJoCo env smoke
  test, Isaac smoke test `is_smoke_adr12_bilevel` (40 it: `Upper/loss` from it 2, first `p` update at it 10 with
  `--warmstart 10`, world common mode of $p$ = 0, 0 blow-ups). Self-collision check: see ADR 0012 "As implemented".

## Runs (started 19:25 CET)
`Reactor/outputs/logs/adr12/run.sh <lower|bilevel> <seed>` → `is_lower_adr12_seed1` (tmux `adr12_lower`),
`is_bilevel_adr12_seed2` (tmux `adr12_bilevel`), 20000 it, checkpoints every 500. Evaluation afterwards:
`Reactor/outputs/logs/adr12/eval.sh` → `Reactor/outputs/s4_adr12/`.

## Port audit: is the code, born on MuJoCo (Mac), right for Isaac Lab? — ≈ 19:35 CET
User: "이 코드가 Mac Mujoco에서 탄생한거라, Isaac sim에 맞게 변경되었는지 검수해". New
`Reactor/sim/isaaclab/check_dynamics.py`: the same actions through `env.step` (Isaac Lab, Newton/MJWarp) and through
MuJoCo with the Mac env's formulas, from the same start state. Run next to the two trainings (2 envs).

**Equal**
- Model constants read back from Isaac Lab vs MJCF: kp 500, kd 4.55–43.0, armature 0.01, friction loss 0.3, effort
  limits 5–139 Nm, joint limits, mass 33.341 kg: all identical. Friction 0.6 (foot spheres) / 1.0 (floor) both sides.
  Solver in Isaac's MJWarp model: implicitfast, pyramidal cone, 100 iterations, as the MJCF.
- Helper wrench: hover with force = weight: pelvis dz −1.4 mm in both; 0.25 weight along x for 0.5 s: 31.79 vs
  31.76 cm, no y/z drift; 50 Nm about z: yaw 398.4° vs 397.6°. So scale, world frame and application at the pelvis match.
- Joint response below the torque limit: identical to 2 decimals at 5 ms resolution (wrist, elbow, knee, shoulder, waist).
- Standing 2 s: pelvis 0.7912 vs 0.7916 m; torque penalty input Στ² 6.5 vs 6.7 Nm². Pushed while standing with
  0.3 / 0.5 / 0.8 weight: pelvis travel equal within 2 mm (friction and contact behave the same).
- First observation after a reset equals the simulator state (no stale buffers); ψ = 0.
- `check_port.py` (env math on identical states): passes, observation max diff 2.4e-7. It had been broken since ADR
  0010 (`n_psi` missing in the stub) and was repaired.
- The IK files synced from the Mac match the reference built here (stored and recomputed IK error equal, same
  $z_\text{nom}$); both sides use the approximate SMPL skeleton (ADR 0002, `dataset/smpl` absent).

**Different**
1. **Torque-saturated joints respond more slowly in Isaac** (up to ≈ 2× on light joints; 16° apart for 1–3 control
   steps on a 57° wrist step, equal again after ≈ 0.2 s). Cause found and reproduced: Newton clamps the summed
   actuator torque per joint (`jnt_actfrcrange`; one position + one velocity actuator per joint), the MJCF clamps per
   actuator (`forcerange`). With implicitfast, a joint-level clamp leaves the damping in the implicit matrix while
   saturated (extra apparent inertia $h\,k_d$). MuJoCo with the clamp moved to the joint and a 2.5 ms step matches
   Isaac to 2 decimals (total |diff| 0.14 vs 9.47 over 60 samples). Not changed: both methods train and are evaluated
   in Isaac, so the comparison is unaffected; it matters for MuJoCo replays of Isaac policies (sim-to-sim).
2. Physics step 2.5 ms (Isaac: 5 ms, 2 substeps) vs 2 ms (MJCF): no visible effect in the tests.
3. **Mac leftovers in the code path (no wrong results found):** the Isaac env still requires `s1b_ik/<clip>/ik.npz`
   and differentiates it at start-up although the paper init does not use it; `train.py` defaults (`--envs 32
   --steps 96 --init rsi`, `--sim mujoco`) and `play.py --init rsi` are the Mac's values, every workstation script
   passes its own; the MuJoCo env has no ψ / paper init, so MuJoCo replays of paper-init policies
   (`eval_tracking`, `s4_compare`, `ckpt_videos` without `--isaac`) start out of distribution: use the Isaac rollouts
   (`play.py --log` + `s4_isaac.py`), as the evaluation already does.

## Dashboard cleanup and TensorBoard for the new runs (19:40–19:50)

- Dashboard (`Reactor/outputs/logs/fix/dashboard/`): summary first, evaluation table grouped as Lower level / Bilevel
  pairs per budget (older runs behind a button), curves default to the ADR 0012 runs, new `Upper/loss` panel.
  `export.py` reads the ADR 0012 runs and `s4_adr12` tables once they exist.
- TensorBoard for the two ADR 0012 runs only: tmux `tb_adr12`, port 6007 (127.0.0.1),
  logdir `Reactor/outputs/logs/adr12/tb/` (symlinks `lower_seed1`, `bilevel_seed2`, plus `guide`).
  `Reactor/outputs/logs/adr12/tb_guide.py` writes a Korean explanation of every scalar into the TEXT tab.
- Deleted the smoke run `Reactor/outputs/s2_tracking/is_smoke_adr12_bilevel` (user's go).

## Results of the ADR 0012 runs (2026-12-15, 06:50–07:10)

Both runs finished 20000 iterations without tracebacks (`model_19999.pt`). Evaluation with
`Reactor/outputs/logs/adr12/eval.sh`: 3 Isaac rollouts × 5 clips, no falls → `Reactor/outputs/s4_adr12/`.

| Metric | IK | Lower level (seed 1) | Bilevel (seed 2) |
|---|---|---|---|
| Survived [%] | 100.0 | 99.68 | 99.68 |
| Body error vs $g(0)$ [cm] | 4.56 | 7.91 | 7.53 |
| Body error vs $g(p)$ [cm] | 4.56 | 7.91 | 7.08 |
| Upper loss $\mathcal L$ | 0.89 | 1.80 | 1.34 |
| Strict sliding [cm/s] | 6.10 | 4.08 | 3.87 |
| Strict float [cm] | 1.94 | 0.02 | 0.01 |
| Ground penetration [% time] | 5.28 | 0.65 | 0.34 |
| Self-penetration [% time] | 10.33 | 0.00 | 0.00 |
| Helper force [% weight] / torque [Nm] | 0 / 0 | 0.31 / 5.82 | 0.45 / 7.17 |

- Tracking performance is about equal. The only consistent difference is $\mathcal L$ (≈ 25 % lower for bilevel, as in
  the 20k/30k/40k pairs before ADR 0012); the gap of the paper's Fig. 6 (0.2 vs 0.45) is not reached.
- Body error vs $g(0)$ favours bilevel by 0.38 cm for the first time, but with one seed per method; per clip the walks
  favour bilevel, 05_02 and 60_01 favour lower level.
- Self-collision on → self-penetration 0 % (pair before ADR 0012: 1.59 % / 4.53 %). Warm start and world-frame
  centering did not widen the gap. Learned $p$: position mean 5.7 cm (max 9.4 cm), orientation mean 6.6°, $p_z = 0$.
- Training end (it ≈ 19900): `Upper/loss` 1.44 (bilevel) vs 1.71 (lower), body error 7.6 vs 7.8 cm.
- Dashboard updated with the new runs and the `s4_adr12` tables.

## Results note and videos (2026-12-15, 07:25–07:30)
- `Reactor/outputs/s4_adr12/videos/{lower,bilevel}/<clip>.mp4`: Isaac rollouts of both `model_19999.pt` with `--human`
  (white robot, blue source human), `--init paper --full`. No falls.
- `Reactor/outputs/s4_adr12/report/`: Obsidian note `ReActor-G1-결과-2026-12-15.md` (tables, per-clip results,
  limits, `![[...]]` video embeds), the 10 videos renamed `reactor_<method>_<clip>.mp4`, and `index.html` (published
  as a private artifact with download buttons).
