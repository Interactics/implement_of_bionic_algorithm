# ReActor (mini) — notes for Claude

Course project (KIT Bionic Algorithms): reimplement *ReActor: Reinforcement Learning for Physics-Aware Motion
Retargeting* on a Unitree G1 (29 DoF, Menagerie MJCF). Tasks: joint retargeting + RL motion tracking in Isaac Lab;
evaluate motion fidelity, foot sliding and collisions (paper Tab. 3). Optional: multi-person mocap.

## Where things are
- `Reactor/core/` simulator-free: motion loading, reference $g(p)$ (eqs. 10–13), reward (Tab. 1), metrics, upper-level
  TTSA gradient (`upper.py`). `Reactor/robots/g1/` MJCF + PAIRS. `Reactor/sim/mujoco/` Mac backend (IK, env, eval).
  `Reactor/sim/isaaclab/` workstation backend (ADR 0009). `Reactor/train.py` PPO (rsl_rl 6.1) for both, `--sim`.
- History and reasons: `docs/devlog/` (newest last), `docs/adr/` (0006 layout, 0007 tracking, 0008 TTSA, 0009 Isaac Lab),
  `docs/architecture.md` (Mermaid block model), `CHANGELOG.md`.

## State (2026-12-10)
- S1 retargeting + IK done; S2 PPO tracking (MuJoCo, Mac) walks finish, dances fall; S3 TTSA implemented (v2 stable),
  but S2 vs S3 is within checkpoint noise at the Mac's ~9 M samples.
- Next: on the RTX 5090 workstation (Isaac Sim 6.2.0, Isaac Lab 3.0.0, Python 3.12 **venv via uv, no conda**) follow
  `Reactor/sim/isaaclab/WORKSTATION.md`: install → `check_asset.py` → smoke test → S2 and S3 from scratch, same budget.
  The Isaac Lab env is written but has never run on Isaac Lab: expect to debug API details on the first run.

## Working rules (from the user)
- Every change: devlog entry, CHANGELOG line, ADR for non-obvious choices, update `docs/architecture.md`.
- Propose an ADR and wait for the user's go before big changes.
- Never commit or push: give the user the git commands. Ask before downloads (other than pip packages the guide lists)
  and before deleting anything.
- Replies: big picture first, LaTeX for math. The user often writes Korean; answer in Korean then.
- (The Mac also mirrors devlogs to an Obsidian vault; skip that on the workstation.)
