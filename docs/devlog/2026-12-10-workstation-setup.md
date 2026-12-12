# 2026-12-10 — Workstation setup: Isaac Lab 3.0.0 on the RTX 5090 (WORKSTATION.md steps 0–5)

**Blocks changed:** new `Reactor/sim/isaaclab/convert_usd.py`; `Reactor/sim/isaaclab/WORKSTATION.md` (fixes found while
following it). No change to `core/`, the env or `train.py`.

## Machine (step 0)
| check | value | needed |
|---|---|---|
| GPU | RTX 5090, 32 GB | — |
| driver | **580.196.07** (CUDA 13.0) | 595.58.03 per Isaac Sim 6.2 docs |
| OS / GLIBC | Ubuntu 22.04.5 / 2.35 | ≥ 22.04 / ≥ 2.35 |
| RAM | 62 GB | ≥ 32 GB |

No sudo on the workstation, so the driver stays at 580 (user decision, 2026-12-10). Everything below runs on 580:
training is kitless (Newton/MJWarp on CUDA), and the 595 requirement is mainly for RTX rendering.

## Install (step 2)
venv `~/venvs/reactor-isaac` (uv, Python 3.12.16), command from WORKSTATION.md with `isaaclab[isaacsim,rsl-rl]`.

| package | version | note |
|---|---|---|
| isaaclab / isaacsim | 3.0.0 / 6.2.0.0 | |
| torch | 2.11.0+cu130 | CUDA ok on the 5090 |
| newton / mujoco-warp / warp-lang | 1.6.1 / 3.12.0 / 1.17.0 | |
| rsl-rl-lib | **6.1.0** | the extra installs 5.5.1; pinned to 6.1.0 like the Mac |
| mujoco | **3.12.0** | not 4.0.1 (see below) |

**mujoco 3.12.0, not 4.0.1.** Isaac Lab's overrides pin `mujoco~=3.12.0` because `mujoco-warp 3.12` and
`isaacsim-core` are built against it. Installing 4.0.1 (as the Mac `requirements.txt` has) breaks that pin. With
3.12.0 the CPU MuJoCo (IK, check_asset's reference side) and MJWarp are the same MuJoCo version, which is what the
sim-to-sim comparison wants anyway. `Reactor.core.reward` and `Reactor.core.upper` self-checks pass with it.
The remaining `uv pip check` warnings (numpy 2.5.5, packaging, fsspec, urllib3, newton-usd-schemas) are the versions
Isaac Lab's overrides file asks for on purpose.

## Checks (step 3)
- torch: `2.11.0+cu130 True NVIDIA GeForce RTX 5090`, a 4096² matmul runs; warp sees 1 CUDA device.
- `isaaclab train` takes no `--headless` flag in 3.0 (kitless is the default); `--max_iterations` works.
- Cartpole smoke test (`Isaac-Cartpole-Direct`, rsl_rl, `physics=newton_mjwarp`): 16 envs × 20 it ok;
  **4096 envs: ≈ 960 k steps/s** (0.033 s collection per iteration). Cartpole is tiny, so this is an upper bound,
  not the G1 number.

## MJCF import needs Kit once (step 5, new `convert_usd.py`)
First `check_asset` run failed at spawn: `ModuleNotFoundError: No module named 'isaacsim.asset'`. In the pip install
the MJCF importer exists only as a Kit extension (`isaacsim/exts/isaacsim.asset.importer.mjcf`); the kitless path in
`MjcfConverter` expects a standalone wheel that is not installed.

Fix without touching the env: convert once with Kit headless, then every kitless run uses Isaac Lab's USD cache in
`Reactor/outputs/isaaclab/usd/`. Catch: the cache key is a hash of the whole spawn cfg, which **includes
`spawn_path`**, filled in by the scene at spawn time (`/World/envs/env_0/Robot`). A first conversion without it gave a
different hash and was not reused. `convert_usd.py` sets the same `spawn_path`, and then `check_asset` gets past the
spawn. (The first try left an unused `usd/g1/` next to the used `usd/g1_1/`; harmless, can be deleted.)

## check_asset (step 5), 1024 envs
```
1. names ok: 29 joints, 14 paired bodies
2. mass: Isaac 33.34 kg, MuJoCo 33.34 kg
3. FK at frame 158: position diff max 0.0 mm, orientation diff max 0.03 deg
4. standing 2 s: pelvis z Isaac 0.791 m, MuJoCo 0.792 m (start 0.790)
5. speed: 101,430 env steps/s with 1024 envs
```
All within the expected ranges (FK ≲ 1 mm / 0.1°, standing within a few mm): the USD G1 is the MuJoCo G1, and the
missing joint `frictionloss` does not show in 2 s of standing. Data came from the Mac (`dataset/CMU/` 5 clips,
`s1b_ik/` 5 clips); no `dataset/smpl/`, so the approximate SMPL skeleton is used, same as on the Mac.

## Smoke tests (step 6)
- `is_smoke` (256 envs, 07_01, 5 it): runs, ≈ 22.6 k steps/s.
- `is_smoke_ttsa` (1024 envs, 5 clips, 3 it, `--ttsa`): runs, ≈ 77 k steps/s, writes `p_0.npz`.

## Training runs started (18:51 local, in parallel on the one GPU)
| run | command | speed (shared GPU) | ETA at start |
|---|---|---|---|
| `is_s2` | 4096 envs × 24 steps, 5 clips, 20000 it, $p = 0$ | ≈ 188 k steps/s | 4 h 46 min |
| `is_s3` | same + `--ttsa --eta 1e-4` | ≈ 97 k steps/s | 5 h 30 min |

20000 it × 98,304 samples ≈ 1.97 B samples each (paper budget ≈ 2 B). S3 is slower because of the CPU-side upper
step and IK re-solves. tmux sessions `is_s2`, `is_s3`; logs in `Reactor/outputs/logs/`. ADR 0009's 50–100 k/s
estimate was low: one run alone would be faster than these shared-GPU numbers.

## Progress videos (new `Reactor/sim/mujoco/ckpt_videos.py`)
The training processes are kitless, so nothing can be watched live. Instead a CPU-side watcher (tmux `videos`,
`nice 10`) plays every 1000th checkpoint in **MuJoCo** (EGL offscreen) on all 5 clips from frame 0 and writes
`<run>/videos/<iter>/<clip>.mp4` (robot + orange reference, ≈ 140 kB per walk clip) and `<run>/videos/metrics.csv`.
This doubles as the sim-to-sim check: an Isaac-trained policy runs unchanged in MuJoCo 3.12. S3 runs use the newest
`p_*.npz` at or before that iteration. MP4 via `imageio-ffmpeg` (bundled ffmpeg, the workstation has none).

First rows (MuJoCo rollout from frame 0; rollouts stop at 10 s, so 60_01 "ok" means 10 of 37 s):
| run, it | 07_01 | 02_01 | 05_02 | 05_06 | 60_01 |
|---|---|---|---|---|---|
| is_s2, 4000 | ok, 6.6 cm | ok, 9.2 cm | ok, 7.9 cm | fell 0.9 s | ok (10 s), 8.0 cm |
| is_s3, 3000 | ok, 8.4 cm | ok, 8.6 cm | ok, 7.0 cm | fell 0.9 s | ok (10 s), 10.5 cm |

Already past the Mac S2b (dances fell there; 07_01 8.2 cm). 07_01 at 4000 it: root force 1.5 % of body weight
(Mac S2: 9.2 %). 05_06 still falls within 1 s at every checkpoint, as on the Mac (0.6 s): likely the start, not the
budget; to look at once the runs end.

## Isaac-side videos (new `Reactor/sim/isaaclab/play.py`)
`play.py <ckpt>` runs the checkpoint in the Isaac Lab env itself (Newton/MJWarp, 1 env, frame 0, deterministic) and
renders with Isaac Lab's **Newton GL visualizer, headless** (pyglet EGL; works on driver 580, Kit RTX not needed).
Two settings matter: `NewtonGLVisualizerCfg(headless=True)` and `cfg.sim.physics.load_visual_shapes = True` (training
skips visual meshes, so without it only the foot collision spheres show). One process per clip, since
`launch_simulation` runs once per process. `ckpt_videos.py --isaac` calls it for every saved checkpoint
→ `videos/<iter>/isaac/<clip>.mp4` (robot only, no reference overlay). 07_01 at 4000 it: same outcome as the MuJoCo
replay (finishes, 2.6 s).

## Runs extended to fill the night (20:15 local)
The user wants the runs done by about 05:00, so the 20000-it runs (would end 23:50 / 00:35) were stopped at 5058 / 4023 it and
restarted **from scratch with 32000 it** (≈ 3.1 B samples each; a first 42000-it start was cut after 4 min when the target moved from 08:00 to 05:00) as `is_s2_long`, `is_s3_long`, rather than resumed:
resuming perturbed the policy on the Mac (S3 devlog), and a fresh run still contains the 20000-it checkpoint for the
paper-budget comparison. Expected end: S2 ≈ 04:05, S3 ≈ 04:50 (S3 speeds up once S2 has freed the GPU).
The stopped `is_s2` / `is_s3` folders are kept (checkpoints up to 5050 / 4000, MuJoCo videos to 4000 / 3000).

## Switch to the paper's initialization (ADR 0010, 23:10 local)
Hoyeon noticed that the paper does not use RSI. ADR 0004/0007 had marked RSI as a deviation to revert before the final
experiments, so the RSI runs were stopped (`is_s2_long` 11278 it, `is_s3_long` 9083 it; folders kept) and the paper's
learned initialization with phase $\psi$ was added behind `--init paper` (details and the chosen unpublished values in
ADR 0010). Smoke test (512 envs, 5 clips, 6 it, `--ttsa`): runs, episodes ≈ 55 steps (50 of them the $\psi$ ramp);
the first frame of `play.py --init paper` shows the noisy T-pose standing at the source root, as intended.
New runs `is_s2_paper` / `is_s3_paper`: 20000 it (paper Tab. 2), started 23:10, expected end ≈ 05:20 / 05:30.
Videos every 2000 it (`ckpt_videos.py --init paper`, tmux `videos`).

## Final results (2026-12-11, both paper-init runs at 19999 it)
Both runs finished (S2 ≈ 05:20, S3 ≈ 06:35 local). MuJoCo replay of the final checkpoint from frame 0, deterministic
policy; error against the original reference $g(0)$, root force as % of body weight, sliding in cm/s:

| clip | S2 · $\psi$ init | S3 · $\psi$ init | S2 · RSI (`is_s2_long`, 10000 it) |
|---|---|---|---|
| 07_01 walk | done · 7.9 cm · 0.2 % · slide 9.0 | done · 7.9 cm · 0.8 % · slide 13.4 | done · 6.8 cm · 0.2 % · slide 10.2 |
| 02_01 walk | done · 7.4 cm · 0.3 % | done · 14.0 cm · 2.5 % | done · 7.0 cm · 0.2 % |
| 05_02 dance | done · 6.5 cm · 0.1 % | done · 7.5 cm · 0.1 % | done · 6.2 cm · 0.3 % |
| 05_06 dance | **done** · 8.9 cm · 1.9 % | fell at 3.4 s | fell at 1.2 s |
| 60_01 salsa (first 10 s) | done · 7.8 cm · 0.0 % | done · 8.5 cm · 0.0 % | done · 7.2 cm · 0.0 % |

Isaac replay (`play.py --init paper`) agrees: S2 5/5, S3 4/5 (05_06 falls at 3.04 s). S3 upper level at the end:
loss 2.8, $p$ moved 4.1 cm / 8.8° on average, $p_z$ −3.2 cm. TensorBoard mean reward 91.4 (S2) vs 75.7 (S3).

What we read from it (one seed, five clips, so small gaps are within checkpoint noise):
- The $\psi$ initialization solves 05_06. RSI starts every episode from the IK pose, which is already wrong there
  (G1's 30° waist-pitch limit), and the episode ends within about a second; with $\psi$ the policy finds its own way into the
  motion and tracks all 7.4 s.
- On the walks RSI is slightly more accurate (6.8 vs 7.9 cm), at half the iterations. Likely the cost of also learning the entry phase.
- S3 does not beat S2 here: 02_01 error doubles and 05_06 is not finished. Part of it is structural (we measure against
  $g(0)$ while S3 tracks $g(p)$), but the artifacts the paper says S3 reduces (sliding, penetration) are not lower either.
  Open question, not a conclusion.

Results page with Isaac videos: https://claude.ai/artifact/JTPGCvX6Gzh1RxLFbKk4xF

## Visualization and analysis tools (2026-12-11)
Blocks R6–R8 in `docs/architecture.md`.
- `render_reference.py` (MuJoCo): source human as capsules next to G1 at the IK pose with the orange $g_t$ frames.
  `show_amass.py`: the same capsule human drawn directly in Newton GL (`ViewerGL.log_capsules`, no asset, no sim).
  No SMPL mesh: the body model is still not downloaded (ADR 0002).
- `play.py`: `--human` (source human next to the robot at the frame the reference is at), `--keep-going` (env never
  terminates, `env.would_fail` keeps the first failure, so the video runs to the clip end), `--log` (per-step pelvis
  wrench, $\psi$, frame, body error, pelvis height), `--start <frame>`.
- 05_06 wrench, final S2: after $\psi$ the force is 1.3 % body weight on average but the torque ≈ 17 Nm (67 Nm peak),
  which the root-force % metric hides. Report torque too in the final tables.
- Airborne start (05_06 f467, split jump): the policy lands in 0.24 s and does not hover on the wrench; the $\psi$
  second is wasted. From frame 0 it jumps on its own (pelvis 0.78 → 0.96 m, wrench ≤ 5 %). Added `--grounded-start`
  (ADR 0010 amendment).
- Pulled `83db33f add evaluation` (S4 tools). Conflicts only in CHANGELOG/README (both sides kept); `eval_tracking.rollout`
  keeps its signature, so `ckpt_videos.py` works unchanged, but MuJoCo evaluation now runs the full clip (60_01: 37 s).
