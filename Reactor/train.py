"""S2: train the G1 tracking policy with rsl_rl PPO, p = 0 fixed (ADR 0007). Hyperparameters from paper Tab. 2.

  .venv/bin/python -m Reactor.train --iters 1000 [--envs 32] [--clips 07_01 05_02 ...] [--run name] [--resume model.pt]

Logs + checkpoints: Reactor/outputs/s2_tracking/<run>/ (tensorboard --logdir Reactor/outputs/s2_tracking).
"""
import argparse
import time

from rsl_rl.runners import OnPolicyRunner

from Reactor.core.motion import WS
from Reactor.sim.mujoco.tracking_env import G1TrackingEnv

CLIP_DIRS = {"02_01": "02", "07_01": "07", "05_02": "05", "05_06": "05", "60_01": "60"}


def clip_path(name):
    return WS / f"dataset/CMU/{CLIP_DIRS[name]}/{name}_poses.npz"


def train_cfg(steps):
    mlp = dict(hidden_dims=[512, 512, 512], activation="elu", obs_normalization=True)
    return dict(
        num_steps_per_env=steps, save_interval=50, obs_groups=dict(actor=["policy"], critic=["policy"]),
        actor=dict(class_name="MLPModel", **mlp, distribution_cfg=dict(class_name="GaussianDistribution", init_std=0.2)),
        critic=dict(class_name="MLPModel", **mlp),
        algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4, clip_param=0.2, gamma=0.97,
                       lam=0.95, entropy_coef=0.0025, learning_rate=1e-3, max_grad_norm=1.0, schedule="adaptive",
                       desired_kl=0.009, value_loss_coef=1.0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--clips", nargs="+", default=["07_01"])
    ap.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--resume")
    a = ap.parse_args()
    env = G1TrackingEnv([clip_path(c) for c in a.clips], num_envs=a.envs)
    runner = OnPolicyRunner(env, train_cfg(a.steps), log_dir=str(WS / "Reactor/outputs/s2_tracking" / a.run))
    if a.resume:
        runner.load(a.resume)
    runner.learn(a.iters)


if __name__ == "__main__":
    main()
