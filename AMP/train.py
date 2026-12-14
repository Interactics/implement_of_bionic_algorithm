"""Train the G1 AMP policy: rsl_rl 6.1 PPO + AMP discriminator (AMP ADR 0001). Needs Isaac Sim (GPU).

  python -m AMP.train --iters 5000 --envs 4096 --seed 1 --run pilot_seed1 [--motion AMP/outputs/motions/walk.npz]
                      [--resume model_N.pt] [Isaac Lab launcher args, e.g. --device cuda:0]
First run `python -m AMP.data.export` (CPU) to build the motion file.

Per PPO iteration (callback after the PPO update): the discriminator is trained for `disc_epochs` epochs over the
policy transitions collected in this iteration (num_envs x steps pairs), in `disc_minibatches` mini-batches; each
mini-batch pairs policy transitions drawn from the replay buffer with as many reference transitions.
Logs: TensorBoard (rsl_rl writer, AMP/* scalars) + AMP/outputs/runs/<run>/disc.csv; disc_<it>.pt next to model_<it>.pt.
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from AMP.amp_wrapper import AmpVecEnv
from AMP.core.discriminator import Discriminator
from AMP.core.replay import ReplayBuffer
from AMP.third_party.pin import WS, check

RUNS = WS / "AMP/outputs/runs"
MOTION = WS / "AMP/outputs/motions/walk.npz"


def train_cfg(steps, save_every):
    """PPO as in Escontrela et al.'s legged_gym-based setup; networks from AMP ADR 0001."""
    mlp = dict(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    return dict(
        num_steps_per_env=steps, save_interval=save_every, obs_groups=dict(actor=["policy"], critic=["policy"]),
        actor=dict(class_name="MLPModel", **mlp, distribution_cfg=dict(class_name="GaussianDistribution", init_std=1.0)),
        critic=dict(class_name="MLPModel", **mlp),
        algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4, clip_param=0.2, gamma=0.99,
                       lam=0.95, entropy_coef=0.01, learning_rate=1e-3, max_grad_norm=1.0, schedule="adaptive",
                       desired_kl=0.01, value_loss_coef=1.0),
    )


def disc_update(disc, opt, motion, replay, n_new, epochs=2, minibatches=4):
    """Train D on the newest data volume. -> mean of the logged scalars."""
    bs = max(1, n_new // minibatches)
    stats = []
    disc.train()
    for _ in range(epochs * minibatches):
        loss, s = disc.loss(motion.sample_pairs(bs), replay.sample(bs))
        opt.zero_grad()
        loss.backward()
        opt.step()
        stats.append(s)
    return {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}


def disc_callback(disc, opt, motion, replay, log_dir, n_new, epochs, minibatches, save_every):
    f = open(Path(log_dir) / "disc.csv", "a", newline="")
    w = None

    def callback(runner, it, *_):
        nonlocal w
        s = disc_update(disc, opt, motion, replay, n_new, epochs, minibatches)
        if runner.logger.writer is not None:
            for k, v in s.items():
                runner.logger.writer.add_scalar(f"AMP/{k}", v, it)
        if w is None:
            w = csv.DictWriter(f, ["it", *s])
            if f.tell() == 0:
                w.writeheader()
        w.writerow(dict(it=it, **s))
        f.flush()
        if it % save_every == 0:
            torch.save(disc.state_dict(), Path(log_dir) / f"disc_{it}.pt")
        torch.save(disc.state_dict(), Path(log_dir) / "disc_latest.pt")
    return callback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--motion", default=str(MOTION))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--resume", help="model_N.pt; the matching disc_N.pt (or disc_latest.pt) is loaded too")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--disc-lr", type=float, default=1e-4)
    ap.add_argument("--disc-epochs", type=int, default=2)
    ap.add_argument("--disc-minibatches", type=int, default=4)
    ap.add_argument("--replay", type=int, default=1_000_000)
    a, rest = ap.parse_known_args()
    check()                                        # warns if the pinned ReActor parts drifted

    from isaaclab.app import add_launcher_args, launch_simulation
    from AMP.core.motion_lib import MotionLib
    from AMP.sim.isaaclab.g1_amp_env import G1AmpEnvCfg, make_env
    from rsl_rl.runners import OnPolicyRunner

    lp = argparse.ArgumentParser()
    add_launcher_args(lp)
    cfg = G1AmpEnvCfg()
    cfg.motion_file = a.motion
    cfg.seed = a.seed
    with launch_simulation(cfg, lp.parse_args(rest)):
        env, venv = make_env(cfg, a.envs)
        dev = env.device
        motion = MotionLib(a.motion, device=dev)
        disc = Discriminator(2 * motion.dim).to(dev)
        opt = torch.optim.Adam(disc.parameters(), lr=a.disc_lr)
        replay = ReplayBuffer(2 * motion.dim, a.replay, device=dev)
        amp_env = AmpVecEnv(venv, disc, replay)
        log_dir = RUNS / a.run
        log_dir.mkdir(parents=True, exist_ok=True)
        runner = OnPolicyRunner(amp_env, train_cfg(a.steps, a.save_every), log_dir=str(log_dir), device=dev)
        if a.resume:
            runner.load(a.resume)
            r = Path(a.resume)
            d = r.with_name(r.name.replace("model_", "disc_"))
            d = d if d.exists() else r.with_name("disc_latest.pt")
            disc.load_state_dict(torch.load(d, map_location=dev))
        runner.iteration_callbacks.append(disc_callback(disc, opt, motion, replay, log_dir, a.envs * a.steps,
                                                        a.disc_epochs, a.disc_minibatches, a.save_every))
        runner.learn(a.iters)


if __name__ == "__main__":
    main()
