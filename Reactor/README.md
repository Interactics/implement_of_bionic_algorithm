# Reactor — mini ReActor on Unitree G1

Phase 2 of the project: a small reimplementation of ReActor (paper Sec. 4–6) on the Unitree G1.
MuJoCo on the Mac first, Isaac Lab on the Linux RTX 5090 workstation later. Layout decision: [ADR 0006](../docs/adr/0006-mini-reactor-layout.md).
The phase-1 baseline (humanoid, per-frame IK + PPO) lives in [`../BasicRetargeting/`](../BasicRetargeting/).

## Layout (folders appear as the steps add code)

```
Reactor/
├── core/          simulator-agnostic, numpy/torch only, batched (N, ...)
│   ├── motion.py      AMASS load + SMPL FK: body positions, rotations, velocities
│   ├── reference.py   parameters p, calibration, g = f(m, p), projection P_P   (Sec. 5)
│   ├── upper.py       TTSA update of p, eqs. (3)-(7)              (Sec. 4)
│   ├── reward.py      tracking reward                             (Tab. 1)
│   └── metrics.py     fidelity, penetration, sliding, floating    (Tab. 3)
├── sim/mujoco/    the only place that imports mujoco (g1.py, spawn_g1.py, show_reference.py)
├── robots/g1/     G1 MJCF from MuJoCo Menagerie + config.py (body pairs, T-pose)
├── train.py       PPO (rsl_rl) + TTSA loop
└── outputs/       git-ignored, one folder per step and clip:
                   s0_spawn/, s1a_reference/<clip>/reference.gif, s1b_ik/<clip>/{ik.npz, overlay.gif, robot.gif}
```

**Rule:** `core/` never imports a simulator. Backends hand it plain arrays, so the same core runs with 8 MuJoCo envs now and 4096 Isaac Lab envs later (`sim/isaaclab/` is added then).

Run from the workspace root as modules, e.g. `.venv/bin/python -m Reactor.sim.mujoco.show_reference`
(core self-checks: `-m Reactor.core.motion`, `-m Reactor.core.reference`).

## Steps

| Step | Paper | What | Status |
|---|---|---|---|
| S0 | – | folder layout, G1 model from Menagerie, `sim/mujoco/spawn_g1.py` | done (stands 3 s on keyframe setpoints) |
| S1a | Sec. 5 | 14 body pairs, T-pose calibration, g = f(m, p) for the 07_01 walk (eqs. 8–14) | done |
| S1b | Sec. 5 | IK of g onto G1 qpos (kinematic baseline + PPO init), Tab. 3 metrics on G1 | done (`-m Reactor.sim.mujoco.kinematic_baseline`) |
| S2 | Sec. 6 | PPO tracking on G1 with a fixed reference (rsl_rl, batched VecEnv) | done: Mac 07_01 alone, then all 5 clips (dances fell); Isaac Lab with paper init $\psi$ (`is_s2_paper`, 20000 it): **all 5 clips finish**, incl. 05_06 (2026-12-11) |
| S3 | Sec. 4 | update p during PPO with TTSA | implemented (`train.py --ttsa`, `eval_tracking.py --params`); Isaac Lab `is_s3_paper` (20000 it): 4/5, 05_06 falls at 3.3 s; no gain over S2 on one seed → more seeds |
| S4 | Tab. 3/4 | IK vs mini ReActor comparison | done on Isaac rollouts (`play.py --full --log` + `-m Reactor.sim.mujoco.s4_isaac`, 2026-12-11): S2 ψ 99.7 % survived, IK artifacts removed except self pen. (Isaac self-collision off); Tab. 4 downstream not done |
