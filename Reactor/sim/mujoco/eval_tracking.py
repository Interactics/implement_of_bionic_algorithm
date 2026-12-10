"""S2 evaluation: run a trained policy from frame 0 of a clip (deterministic), Tab. 3 metrics, GIFs.

  .venv/bin/python -m Reactor.sim.mujoco.eval_tracking Reactor/outputs/s2_tracking/<run>/model_999.pt [--clip 07_01]
      [--params Reactor/outputs/s2_tracking/<run>/p_950.npz]   # S3: track the reference g(p) of learned parameters

Writes Reactor/outputs/s2_tracking/<run>/eval_<clip>/{rollout.npz, overlay.gif, robot.gif} and prints the metrics
next to the S1b IK baseline of the same clip.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from Reactor.core import metrics
from Reactor.core.motion import WS
from Reactor.sim.mujoco.g1 import build_reference
from Reactor.sim.mujoco.kinematic_baseline import probe, render
from Reactor.sim.mujoco.tracking_env import DT, G1TrackingEnv
from Reactor.train import clip_path, train_cfg


def rollout(ckpt, clip, p=None):
    """-> env, Q, W, frames, err (vs the original reference g(0), i.e. source fidelity), fell, err_p (vs g(p))."""
    env = G1TrackingEnv([clip_path(clip)], num_envs=1)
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
            obs, _, done, x = env.step(policy(obs))
            if done[0]:
                fell = not bool(x["time_outs"][0])
                break
            Q.append(d.qpos.copy())
            W.append(d.xfrc_applied[env.pelvis].copy())
            frames.append(env._frame(0, env.episode_length_buf[0].item()))
            err.append(np.linalg.norm(g0["x"][frames[-1]] - d.xpos[env.bodies], axis=-1))
            err_p.append(np.linalg.norm(c["g"]["x"][frames[-1]] - d.xpos[env.bodies], axis=-1))
    return env, np.array(Q), np.array(W), np.array(frames), np.array(err), fell, np.array(err_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--clip", default="07_01")
    ap.add_argument("--params")
    a = ap.parse_args()
    p = None
    if a.params:
        z = np.load(a.params)
        p = dict(pos=z["pos"], ori=z["ori"], z=float(z["z"]))
    env, Q, W, frames, err, fell, err_p = rollout(a.ckpt, a.clip, p)
    c, model, data = env.clips[0], env.model, env.datas[0]
    out = Path(a.ckpt).parent / f"eval_{a.clip}"
    out.mkdir(exist_ok=True)
    fps = 1 / DT
    m = build_reference(clip_path(a.clip), model, data)[0]
    contact = metrics.reference_contact(m["x"], m["fps"])[frames]      # source contact at the policy's frames
    res = metrics.table(*probe(model, data, Q), contact, fps)
    np.savez(out / "rollout.npz", qpos=Q, wrench=W, frames=frames, err_pos=err, err_pos_p=err_p, fell=fell)
    g = {k: c["g"][k][frames] for k in ("x", "R")}
    render(model, data, Q, g, fps, out / "overlay.gif")
    render(model, data, Q, None, fps, out / "robot.gif")
    ik = np.load(WS / f"Reactor/outputs/s1b_ik/{a.clip}/ik.npz")
    res_ik = metrics.table(*probe(model, data, ik["qpos"]), metrics.reference_contact(m["x"], m["fps"]), m["fps"])
    print(f"{a.clip}: {'FELL' if fell else 'finished'} after {len(Q) * DT:.2f} s of {c['T'] / c['fps']:.2f} s; "
          f"body err {err.mean() * 100:.1f} cm (vs g(p) {err_p.mean() * 100:.1f}; IK {ik['err_pos'].mean() * 100:.1f}); "
          f"root force {np.abs(W[:, :3]).sum(1).mean() / (33.3 * 9.81) * 100:.1f} % of weight")
    for k in res:
        print(f"  {k:14s} policy {res[k]:7.2f}   IK {res_ik[k]:7.2f}")


if __name__ == "__main__":
    main()
