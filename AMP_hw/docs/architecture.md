# AMP_hw architecture

State 2026-12-16: H0–H4 built for option G1; smoke test and `hw_g1_seed1` (4096 envs, 2000 it) ran.

| Block | Where | Runs on | State |
|---|---|---|---|
| H0 upstream clone | `third_party/AMP_for_hardware` (git-ignored, commit `bfb0dbd`) | — | cloned |
| H1 vendored algorithm | `amp_rsl_rl/` = their rsl_rl 1.0.2, imports renamed (`vendor.py`, `VENDOR_DIFF.txt`) | CPU/GPU | imports cleanly; runner/AMPLoader need `pybullet_utils` (not installed) |
| H2 tests | `tests/test_cpu.py`, `tests/test_g1_adapter.py` | CPU | 13/13; their-vs-our D cross-check; their runner on a fake env |
| H3 adapter | `g1/adapter.py` (`TheirG1Env`), `g1/runner.py` (`G1AMPLoader`, their cfg) | GPU | CPU-tested |
| H4 entry points | `train_g1.py`, `g1/eval_rollout.py`, `g1/style_log.py`, `compare.py` | GPU / CPU | smoke test + `hw_g1_seed1` done |

```mermaid
flowchart LR
  H0["H0 clone (pinned)"] -- vendor.py --> H1["H1 amp_rsl_rl<br/>AMPOnPolicyRunner, AMPPPO,<br/>AMPDiscriminator (authors, verbatim)"]
  H1 --> RUN["their runner"]
  LD["G1AMPLoader<br/>(walk.npz)"] -- "registered as their AMPLoader" --> RUN
  RUN -- "their VecEnv API" --> AD["H3 TheirG1Env adapter<br/>a/2, obs 93/99, terminal s'"]
  AD -- "import only" --> ENV["AMP/sim/isaaclab/g1_amp_env.py<br/>(our G1 env, cfg: squared task reward)"]
  ENV --> ISAAC["Isaac Lab / Newton (GPU)"]
  OURS["AMP/core (ours)"] --> H2["H2 CPU tests"]
  H1 --> H2
```
