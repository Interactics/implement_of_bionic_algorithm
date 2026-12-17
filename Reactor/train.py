"""S2: train the G1 tracking policy with rsl_rl PPO, p = 0 fixed (ADR 0007). Hyperparameters from paper Tab. 2.

  .venv/bin/python -m Reactor.train --iters 1000 [--envs 32] [--clips 07_01 05_02 ...] [--run name] [--resume model.pt [--params p_latest.npz]] [--seed N] [--save-every 50]
  S3 (ADR 0008): add --ttsa [--eta 1e-4] [--ik-every 100] [--warmstart 1000] to update the retargeting parameters p
  every iteration after the warm start (ADR 0012); --upper-log logs the same upper loss in a lower-level-only run.
  Workstation (ADR 0009): --sim isaaclab --envs 4096 --steps 24 [Isaac Lab launcher args, e.g. --device cuda:0].

Logs + checkpoints: Reactor/outputs/s2_tracking/<run>/ (tensorboard --logdir Reactor/outputs/s2_tracking).
"""
import argparse
import time

import numpy as np

from rsl_rl.runners import OnPolicyRunner

from Reactor.core import reference as ref
from Reactor.core import upper
from Reactor.core.motion import WS
from Reactor.sim.mujoco.tracking_env import G1TrackingEnv

CLIP_DIRS = {"02_01": "02", "07_01": "07", "05_02": "05", "05_06": "05", "60_01": "60"}


def clip_path(name):
    return WS / f"dataset/CMU/{CLIP_DIRS[name]}/{name}_poses.npz"


def train_cfg(steps, save_every=50):
    mlp = dict(hidden_dims=[512, 512, 512], activation="elu", obs_normalization=True)
    return dict(
        num_steps_per_env=steps, save_interval=save_every, obs_groups=dict(actor=["policy"], critic=["policy"]),
        actor=dict(class_name="MLPModel", **mlp, distribution_cfg=dict(class_name="GaussianDistribution", init_std=0.2)),
        critic=dict(class_name="MLPModel", **mlp),
        algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4, clip_param=0.2, gamma=0.97,
                       lam=0.95, entropy_coef=0.0025, learning_rate=1e-3, max_grad_norm=1.0, schedule="adaptive",
                       desired_kl=0.009, value_loss_coef=1.0),
    )


def ttsa(env, eta, ik_every, log_dir, delta=0.5, save_every=50, warmstart=0, frozen=False):
    """rsl_rl iteration callback: eqs. 3, 6, 7 -> p <- P(p - eta d~_p L), then rebuild g (and the IK starts).
    ADR 0012: no update of p while it < warmstart (paper Fig. 6, the lower level first learns to track) or if frozen
    (lower-level-only run with --upper-log); the upper loss L is logged either way, so both methods have the curve."""
    env.record = True
    from Reactor.core.motion import R_ALIGN
    R_t = R_ALIGN @ env.clips[0]["c"]["R_nom"]    # nominal target frames in world (the same for every clip)

    def callback(runner, it, *_):
        xm, Rm, zn, xs, Rs, k = env.take_batch()
        if len(k) == 0:
            return
        L, g = 0.0, {"pos": 0.0, "ori": 0.0, "z": 0.0}
        for clip in np.unique(k):                 # calibration c depends on the clip's body shape -> group by clip
            sel = k == clip
            Lc, gc = upper.gradient(xm[sel], Rm[sel], zn[sel], xs[sel], Rs[sel], env.clips[clip]["c"], env.p)
            w = sel.mean()                        # eq. 7: mean over all pairs in D
            L += w * Lc
            g = {key: g[key] + w * gc[key] for key in g}
        w = runner.logger.writer
        if frozen or it < warmstart:
            if w is not None:
                w.add_scalar("Upper/loss", L, it)
            return
        p = {key: env.p[key] - eta * g[key] for key in g}
        # ADR 0008 amendment: no common shift of all bodies (S3 v1 drifted 7 cm sideways, chasing the robot's
        # tracking bias). ADR 0012: the mean is taken in world coordinates (nominal frames), not over local frames.
        p["pos"] = ref.remove_common(p["pos"], R_t)
        p = ref.project(p, delta, delta, delta, z_min=0.0)   # ADR 0011: p_z >= 0, no foot target under the floor
        env.set_params(p)                         # also recomputes z_nom(p) for every clip
        if ik_every and (it + 1) % ik_every == 0:
            env.refresh_ik()
        if w is not None:
            w.add_scalar("Upper/loss", L, it)
            w.add_scalar("Upper/p_z_cm", p["z"] * 100, it)
            w.add_scalar("Upper/z_nom_cm_mean", np.mean([c["z_nom"] for c in env.clips]) * 100, it)
            w.add_scalar("Upper/p_pos_cm_mean", np.linalg.norm(p["pos"], axis=1).mean() * 100, it)
            w.add_scalar("Upper/p_ori_deg_mean", np.degrees(np.linalg.norm(p["ori"], axis=1).mean()), it)
            w.add_scalar("Upper/grad_pos_norm", np.linalg.norm(g["pos"]), it)
        if it % save_every == 0:                  # same cadence as the model checkpoints -> pair model_N with p_N
            np.savez(f"{log_dir}/p_{it}.npz", **p, loss=L)
        np.savez(f"{log_dir}/p_latest.npz", **p, loss=L, it=it)   # pairs with the final model (saved off-cadence)
    return callback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--clips", nargs="+", default=["07_01"])
    ap.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--resume")
    ap.add_argument("--params", help="S3 resume: start the upper level from this p (e.g. <run>/p_latest.npz), not p = 0")
    ap.add_argument("--ttsa", action="store_true")
    ap.add_argument("--eta", type=float, default=1e-4)
    ap.add_argument("--ik-every", type=int, default=100)
    ap.add_argument("--warmstart", type=int, default=1000,
                    help="--ttsa: iterations before the first update of p (paper Fig. 6); the upper loss is logged from 0")
    ap.add_argument("--upper-log", action="store_true",
                    help="lower-level-only run: log the upper loss L (p stays 0), to compare with a --ttsa run")
    ap.add_argument("--sim", choices=["mujoco", "isaaclab"], default="mujoco")
    ap.add_argument("--grounded-start", action="store_true", help="isaaclab: no episode starts in flight phases")
    ap.add_argument("--save-every", type=int, default=50, help="checkpoint (and S3 p_N.npz) interval [iterations]")
    ap.add_argument("--seed", type=int, help="seeds python/numpy/torch/warp (Isaac Lab cfg.seed); unset = unseeded")
    ap.add_argument("--init", choices=["rsi", "paper"], default="rsi",
                    help="isaaclab: RSI from IK (ADR 0007) or the paper's learned init with phase psi (ADR 0010)")
    a, rest = ap.parse_known_args()
    clips = [clip_path(c) for c in a.clips]
    if a.sim == "mujoco":
        if rest:
            ap.error(f"unrecognized arguments: {rest}")
        if a.seed is not None:
            import random, torch
            random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        learn(a, G1TrackingEnv(clips, num_envs=a.envs, seed=a.seed or 0))
        return
    from isaaclab.app import add_launcher_args, launch_simulation
    from Reactor.sim.isaaclab.g1_tracking_env import G1TrackingEnvCfg, make_env
    lp = argparse.ArgumentParser()
    add_launcher_args(lp)
    cfg = G1TrackingEnvCfg()
    cfg.init = a.init
    cfg.grounded_start = a.grounded_start
    cfg.seed = a.seed                             # DirectRLEnv seeds everything at env init, before the networks
    with launch_simulation(cfg, lp.parse_args(rest)):
        env, venv = make_env(cfg, clips, a.envs)
        learn(a, env, venv, env.device)


def learn(a, env, venv=None, device="cpu"):
    """env: the tracking env (S3 hooks); venv: what rsl_rl steps (the env itself, or Isaac Lab's wrapper)."""
    log_dir = str(WS / "Reactor/outputs/s2_tracking" / a.run)
    runner = OnPolicyRunner(venv or env, train_cfg(a.steps, a.save_every), log_dir=log_dir, device=device)
    if a.resume:
        runner.load(a.resume)
    if a.params:                                  # continue S3 with the p the checkpoint was trained with
        z = np.load(a.params)
        env.set_params(dict(pos=z["pos"], ori=z["ori"], z=float(z["z"])))
    if a.ttsa or a.upper_log:
        runner.iteration_callbacks.append(ttsa(env, a.eta, a.ik_every, log_dir, save_every=a.save_every,
                                               warmstart=a.warmstart, frozen=not a.ttsa))
    runner.learn(a.iters)


if __name__ == "__main__":
    main()
