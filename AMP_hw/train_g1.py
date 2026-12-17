"""Train the G1 with the authors' AMP algorithm (AMP_hw ADR 0001, option G1). Needs Isaac Sim (GPU).

  python -m AMP_hw.train_g1 --iters 2000 --envs 4096 --seed 1 --run hw_g1_seed1   [Isaac Lab launcher args]

Algorithm = the authors' AMPOnPolicyRunner / AMPPPO / AMPDiscriminator (AMP_hw.amp_rsl_rl, verbatim) with their
a1_amp_config.py values (AMP_hw/g1/runner.py train_cfg). Env = our G1AmpEnv (AMP/sim/isaaclab/g1_amp_env.py,
imported) through AMP_hw/g1/adapter.py, with their task-reward form (squared, sigma 0.25) set by cfg.
Logs and checkpoints: AMP_hw/outputs/runs/<run>/ (their TensorBoard tags and model_<it>.pt format).
"""
import argparse
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
RUNS = HERE / "outputs/runs"
MOTION = WS / "AMP/outputs/motions/walk.npz"


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--motion", default=str(MOTION))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--min-normalized-std", type=float, default=0.05, help="theirs per A1 joint: 0.05 / 0.02 / 0.05")
    ap.add_argument("--init-noise-std", type=float, default=1.0, help="theirs; x action scale 0.25 = 0.25 rad")
    return ap


def env_cfg(a):
    from AMP.sim.isaaclab.g1_amp_env import G1AmpEnvCfg
    cfg = G1AmpEnvCfg()
    cfg.motion_file = a.motion
    cfg.seed = a.seed
    cfg.task_reward_form = "squared"      # their _reward_tracking_*: exp(-err^2 / 0.25), scales 1.5 / 0.5
    cfg.task_sigma = 0.25
    cfg.rsi_prob = 1.0
    return cfg


def main():
    a, rest = parser().parse_known_args()
    import torch
    from isaaclab.app import add_launcher_args, launch_simulation
    from AMP.third_party.pin import check
    from AMP_hw.g1 import runner as hw_runner                     # registers the G1 loader before their runner
    from AMP_hw.g1 import style_log
    from AMP_hw.g1.adapter import TheirG1Env
    from AMP_hw.vendor import check as vendor_check

    check()
    assert vendor_check(), "AMP_hw/amp_rsl_rl differs from the pinned upstream + import rename"
    lp = argparse.ArgumentParser()
    add_launcher_args(lp)
    cfg = env_cfg(a)
    with launch_simulation(cfg, lp.parse_args(rest)):
        from AMP.sim.isaaclab.g1_amp_env import G1AmpEnv
        torch.manual_seed(a.seed)
        cfg.scene.num_envs = a.envs
        env = TheirG1Env(G1AmpEnv(cfg))
        log_dir = RUNS / a.run
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "args.json").write_text(json.dumps(vars(a), indent=1))
        tc = hw_runner.train_cfg(a.motion, a.steps, a.save_every, a.min_normalized_std, a.init_noise_std)
        (log_dir / "train_cfg.json").write_text(json.dumps(tc, indent=1))
        runner = hw_runner.AMPOnPolicyRunner(env, tc, log_dir=str(log_dir), device=env.device)
        style_log.install(runner)                                # logs r_s, D(pi) per iteration; no edit of theirs
        runner.learn(a.iters, init_at_random_ep_len=True)        # as legged_gym/scripts/train.py


if __name__ == "__main__":
    main()
