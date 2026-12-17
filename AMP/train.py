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
import json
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


def train_cfg(steps, save_every, init_std=1.0, entropy_coef=0.01, mini_batches=4):
    """PPO as in Escontrela et al.'s legged_gym-based setup; networks from AMP ADR 0001.
    Paper: init_std 0.25, 6 mini-batches, entropy not stated (AMP ADR 0002, devlog 2026-12-16-paper-audit)."""
    mlp = dict(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    return dict(
        num_steps_per_env=steps, save_interval=save_every, obs_groups=dict(actor=["policy"], critic=["policy"]),
        actor=dict(class_name="MLPModel", **mlp, distribution_cfg=dict(class_name="GaussianDistribution", init_std=init_std)),
        critic=dict(class_name="MLPModel", **mlp),
        algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=mini_batches, clip_param=0.2, gamma=0.99,
                       lam=0.95, entropy_coef=entropy_coef, learning_rate=1e-3, max_grad_norm=1.0, schedule="adaptive",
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


def parser():
    """CLI. Defaults = pilot 1 (AMP ADR 0001); the authors'-code values are in the help texts (AMP ADR 0002)."""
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
    ap.add_argument("--disc-epochs", type=int, default=2, help="D steps/iteration = epochs x minibatches (code: 5x4)")
    ap.add_argument("--disc-minibatches", type=int, default=4)
    ap.add_argument("--replay", type=int, default=1_000_000)
    ap.add_argument("--init-std", type=float, default=1.0, help="action std at start; target noise = std x 0.5 rad (code: 1.0 x 0.25 = 0.25 rad)")
    ap.add_argument("--entropy-coef", type=float, default=0.01, help="PPO entropy bonus (not in the paper)")
    ap.add_argument("--mini-batches", type=int, default=4, help="PPO mini-batches per epoch (paper: 6)")
    ap.add_argument("--disc-wd-trunk", type=float, default=0.0, help="D weight decay, hidden layers (code: 1e-3)")
    ap.add_argument("--disc-wd-head", type=float, default=0.0, help="D weight decay, output layer (code: 1e-1)")
    ap.add_argument("--disc-activation", choices=["elu", "relu"], default="elu", help="paper: elu, code: relu")
    ap.add_argument("--gp-form", choices=["paper", "code"], default="paper",
                    help="paper: MSE+MSE+(w/2)GP (Eq. 3); code: 0.5(MSE+MSE)+w GP")
    ap.add_argument("--task-reward", choices=["abs", "squared"], default="abs", help="code: squared")
    ap.add_argument("--task-sigma", type=float, default=0.25)
    ap.add_argument("--w-task", type=float, default=0.35, help="paper 0.35 (code: lerp 0.3)")
    ap.add_argument("--w-style", type=float, default=0.65, help="paper 0.65 (code: 0.7)")
    ap.add_argument("--style-coef", type=float, default=1.0, help="r_s scale (code: amp_reward_coef 2.0)")
    ap.add_argument("--rsi-prob", type=float, default=1.0, help="reference start probability, else stand pose")
    return ap


def build_disc(a, in_dim, device="cpu"):
    """-> (discriminator, its Adam optimizer) from the CLI arguments."""
    disc = Discriminator(in_dim, activation=a.disc_activation, gp_form=a.gp_form).to(device)
    opt = torch.optim.Adam(disc.param_groups(a.disc_wd_trunk, a.disc_wd_head), lr=a.disc_lr)
    return disc, opt


def apply_env_args(cfg, a):
    cfg.motion_file = a.motion
    cfg.seed = a.seed
    cfg.task_reward_form = a.task_reward
    cfg.task_sigma = a.task_sigma
    cfg.rsi_prob = a.rsi_prob
    return cfg


def main():
    ap = parser()
    a, rest = ap.parse_known_args()
    check()                                        # warns if the pinned ReActor parts drifted

    from isaaclab.app import add_launcher_args, launch_simulation
    from AMP.core.motion_lib import MotionLib
    from AMP.sim.isaaclab.g1_amp_env import G1AmpEnvCfg, make_env
    from rsl_rl.runners import OnPolicyRunner

    lp = argparse.ArgumentParser()
    add_launcher_args(lp)
    cfg = apply_env_args(G1AmpEnvCfg(), a)
    with launch_simulation(cfg, lp.parse_args(rest)):
        env, venv = make_env(cfg, a.envs)
        dev = env.device
        motion = MotionLib(a.motion, device=dev)
        disc, opt = build_disc(a, 2 * motion.dim, dev)
        replay = ReplayBuffer(2 * motion.dim, a.replay, device=dev)
        amp_env = AmpVecEnv(venv, disc, replay, a.w_task, a.w_style, a.style_coef)
        log_dir = RUNS / a.run
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "args.json").write_text(json.dumps(vars(a), indent=1))
        runner = OnPolicyRunner(amp_env, train_cfg(a.steps, a.save_every, a.init_std, a.entropy_coef, a.mini_batches),
                                log_dir=str(log_dir), device=dev)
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
