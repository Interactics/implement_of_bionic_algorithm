# 2026-12-15 · First Isaac Sim run: smoke test (64 envs, 20 iterations)

## Big picture
The AMP env, trainer and discriminator callback had never run on Isaac Sim. The user approved a short smoke test on
ids-rima-01 (decision card, 2026-12-15 06:50: "Run the smoke test"; the pilot is not approved). The ReActor ADR 0012
runs had finished (both at `model_19999`, 2026-12-14 23:50). **Result: AMP trains end to end after one fix.** All
logged numbers are finite and in range. Blocks touched: A3 (env, new `convert_usd.py`).

## Fix: one-time MJCF → USD conversion with Kit (A3)
Why: the first run failed at spawn with `ModuleNotFoundError: No module named 'isaacsim.asset'`. The env runs
kitless (Newton/MJWarp), but the Isaac Sim 6.2 pip wheels ship the MJCF importer only as a Kit extension. ReActor
has the same issue and solves it with a one-time Kit conversion whose USD Isaac Lab then caches. AMP has its own asset
cfg and cache (`AMP/outputs/isaaclab/usd/`, from the pinned MJCF), so it needs its own converter.
What: `AMP/sim/isaaclab/convert_usd.py`, the same mechanism as ReActor's, but on AMP's `g1_cfg()` (cache key includes
`spawn_path = /World/envs/env_0/Robot`). Ran once: `AMP/outputs/isaaclab/usd/g1/g1.usda`. No other code change.

## Smoke test result
`python -m AMP.train --iters 20 --envs 64 --seed 1 --run smoke` → exit 0, 20 iterations in about 8 s,
`model_0.pt`, `model_19.pt`, `disc_0.pt`, `disc_latest.pt`, `disc.csv` and TensorBoard written.

| Quantity | Iteration 0 → 19 | Expected |
|---|---|---|
| Steps/s (64 envs) | 4.0–5.0 k | (not representative of 4096 envs) |
| Discriminator loss $\mathcal{L}_D$ | 1.25 → 0.19 | decreasing, finite |
| Gradient penalty $\mathbb{E}\lVert\nabla D\rVert^2$ | 0.040 → 0.005 | small |
| $D$ on reference / policy | 0.38 / −0.33 → 0.91 / −0.91 | towards +1 / −1 |
| Style reward $r_s$ (step mean) | 0.19–0.33 (one 0.77 at the start, untrained $D$) | in [0, 1] ✓ |
| Task reward $r_g$ (step mean) | 0.13–0.17 (max 2.0) | low for an untrained policy |
| Episode length | 22 → 34 steps (0.4–0.7 s) | short: the random policy falls |
| Command errors | $v_{xy}$ ≈ 1.0 m/s, $\omega_z$ ≈ 4.2 rad/s | large while falling |

## Things to watch in the pilot (no change made)
1. **Learning rate collapses** to 1e-5 within 20 iterations: the adaptive schedule (desired KL 0.01) sees large KL
   steps with `init_std = 1.0` on 29 joints (±0.5 rad of target noise). It may recover once episodes get longer;
   if not, lower `init_std` (e.g. 0.5) or use a fixed learning rate. Design decision for the user if needed.
2. **The discriminator wins fast** ($D$ ≈ ±0.9 after 20 iterations), so $r_s$ is low while the policy still falls.
   Normal at the start of AMP; if $r_s$ stays near 0 in the pilot, the usual knobs are a smaller D learning rate or
   fewer D epochs.
3. With only 5.5 s of reference motion (two walks) the discriminator can memorize; watch $D(\text{ref})$ vs
   $D(\pi)$ in TensorBoard (`AMP/*`).

## Still untested
`python -m AMP.eval rollout` (Isaac). The 4096-env speed (only measured at 64 envs).
