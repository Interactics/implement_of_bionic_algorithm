"""S2 evaluation: run a trained policy from frame 0 of a clip (deterministic), Tab. 3 metrics, GIFs.

  .venv/bin/python -m Reactor.sim.mujoco.eval_tracking Reactor/outputs/s2_tracking/<run>/model_999.pt [--clip 07_01]
      [--params Reactor/outputs/s2_tracking/<run>/p_950.npz]   # S3: track the reference g(p) of learned parameters
      [--no-wrench]   # S4: helper root wrench forced to 0 (is the motion physically possible on its own?)
      [--no-gif]

The whole clip is evaluated (the 10 s training episode cap is lifted).

Writes Reactor/outputs/s2_tracking/<run>/eval_<clip>/{rollout.npz, overlay.gif, robot.gif} and prints the metrics
next to the S1b IK baseline of the same clip.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from Reactor.core import metrics, upper
from Reactor.core.motion import WS
from Reactor.robots.active import MASS, SUFFIX
from Reactor.sim.mujoco.g1 import build_reference
from Reactor.sim.mujoco.kinematic_baseline import probe, render
from Reactor.sim.mujoco.tracking_env import DT, G1TrackingEnv
from Reactor.train import clip_path, train_cfg


def rollout(ckpt, clip, p=None, no_wrench=False):
    """-> env, Q, W, frames, err (vs the original reference g(0), i.e. source fidelity), fell, err_p (vs g(p))."""
    env = G1TrackingEnv([clip_path(clip)], num_envs=1)
    env.max_episode_length = 10 ** 9            # evaluate the full clip, not just the 10 s training episode
    g0 = env.clips[0]["g"]
    if p is not None:
        env.set_params(p)
        env.refresh_ik()
    env.fixed_start = 0
    env.reset_idx(np.array([0]))
    env.obs = env._observe()
    runner = OnPolicyRunner(env, train_cfg(96), log_dir=None)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy()
    c, d = env.clips[0], env.datas[0]
    Q, W, frames, err, err_p = [d.qpos.copy()], [], [0], [], []
    obs = env.get_observations()
    with torch.no_grad():
        while True:
            act = policy(obs)
            if no_wrench:
                act[:, env.nj:] = 0.0           # deadband(0) = 0: no helper force at all
            obs, _, done, x = env.step(act)
            if done[0]:
                fell = not bool(x["time_outs"][0])
                break
            Q.append(d.qpos.copy())
            W.append(d.xfrc_applied[env.pelvis].copy())
            frames.append(env._frame(0, env.episode_length_buf[0].item()))
            err.append(np.linalg.norm(g0["x"][frames[-1]] - d.xpos[env.bodies], axis=-1))
            err_p.append(np.linalg.norm(c["g"]["x"][frames[-1]] - d.xpos[env.bodies], axis=-1))
    return env, np.array(Q), np.array(W), np.array(frames), np.array(err), fell, np.array(err_p)


def ik_metrics(clip, model, data, rate=None):
    """S1b IK baseline of a clip: Tab. 3 metrics over the whole clip (kinematic, no physics).
    rate (ADR 0012): resample to this rate [Hz] first, so finite-difference metrics (sliding) are measured like the
    policies' (50 Hz); None = the clip's own rate (120/60 Hz, slightly noisier speeds)."""
    m = build_reference(clip_path(clip), model, data)[0]
    ik = np.load(WS / f"Reactor/outputs/s1b_ik{SUFFIX}/{clip}/ik.npz")
    fps = m["fps"]
    idx = np.arange(len(ik["qpos"])) if rate is None else \
        np.round(np.arange(0, (len(ik["qpos"]) - 1) / fps, 1 / rate) * fps).astype(int)
    res = metrics.table(*probe(model, data, ik["qpos"][idx]), metrics.reference_contact(m["x"], fps)[idx], rate or fps,
                        metrics.strict_contact(m["x"], fps)[idx])
    T = len(ik["qpos"]) / fps
    ex, er = ik["err_pos"][idx], ik["err_rot"][idx]
    return dict(fell=False, dur_s=T, clip_s=T, body_cm=ex.mean() * 100, body_p_cm=ex.mean() * 100,
                upper_L=float((upper.W_X * ex ** 2 + upper.W_R * er ** 2).sum(-1).mean()),
                force_pct=0.0, torque_nm=0.0, **res)


def evaluate(ckpt, clip, p=None, no_wrench=False, gifs=True, tag=""):
    """One policy on one clip from frame 0 -> dict of Tab. 3 metrics + survival, body error, root force."""
    env, Q, W, frames, err, fell, err_p = rollout(ckpt, clip, p, no_wrench)
    c, model, data = env.clips[0], env.model, env.datas[0]
    m = build_reference(clip_path(clip), model, data)[0]
    contact = metrics.reference_contact(m["x"], m["fps"])[frames]      # source contact at the policy's frames
    if len(Q) < 3:                              # fell at once: no motion to measure
        res = dict.fromkeys(("ground_time", "ground_cm", "self_time", "self_cm", "slide_cm_s", "float_cm",
                             "contact_frac", "slide_strict_cm_s", "float_strict_cm"), np.nan)
    else:
        res = metrics.table(*probe(model, data, Q), contact, 1 / DT, metrics.strict_contact(m["x"], m["fps"])[frames])
    if gifs:
        out = Path(ckpt).parent / f"eval_{clip}{tag}"
        out.mkdir(exist_ok=True)
        np.savez(out / "rollout.npz", qpos=Q, wrench=W, frames=frames, err_pos=err, err_pos_p=err_p, fell=fell)
        render(model, data, Q, {k: c["g"][k][frames] for k in ("x", "R")}, 1 / DT, out / "overlay.gif")
        render(model, data, Q, None, 1 / DT, out / "robot.gif")
    force = np.abs(W[:, :3]).sum(1).mean() / (MASS * 9.81) * 100 if len(W) else 0.0
    torque = np.linalg.norm(W[:, 3:6], axis=1).mean() if len(W) else 0.0   # helper root torque [Nm] (force % hides it)
    return dict(fell=fell, dur_s=len(Q) * DT, clip_s=c["T"] / c["fps"], body_cm=err.mean() * 100 if len(err) else np.nan,
                body_p_cm=err_p.mean() * 100 if len(err_p) else np.nan, upper_L=np.nan, force_pct=force, torque_nm=torque, **res), env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--clip", default="07_01")
    ap.add_argument("--params")
    ap.add_argument("--no-wrench", action="store_true")
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    r, env = evaluate(a.ckpt, a.clip, load_params(a.params), a.no_wrench, not a.no_gif, "_nowrench" if a.no_wrench else "")
    ik = ik_metrics(a.clip, env.model, env.datas[0])
    print(f"{a.clip}: {'FELL' if r['fell'] else 'finished'} after {r['dur_s']:.2f} s of {r['clip_s']:.2f} s; "
          f"body err {r['body_cm']:.1f} cm (vs g(p) {r['body_p_cm']:.1f}; IK {ik['body_cm']:.1f}); "
          f"root force {r['force_pct']:.1f} % of weight")
    for k in ("ground_time", "ground_cm", "self_time", "self_cm", "slide_cm_s", "float_cm", "contact_frac"):
        print(f"  {k:14s} policy {r[k]:7.2f}   IK {ik[k]:7.2f}")


def load_params(path):
    if not path:
        return None
    z = np.load(path)
    return dict(pos=z["pos"], ori=z["ori"], z=float(z["z"]))


if __name__ == "__main__":
    main()
