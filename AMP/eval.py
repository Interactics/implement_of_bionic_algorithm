"""Evaluate AMP rollouts with the SHARED metrics (pinned ReActor metrics + probe), AMP ADR 0001 *Evaluation*.

  rollout (needs Isaac Sim, GPU; UNTESTED so far):
    python -m AMP.eval rollout --checkpoint AMP/outputs/runs/<run>/model_N.pt [--seconds 10] [--repeats 4]
      -> AMP/outputs/eval/<run>/rollouts/<k>.npz with qpos (T,36) MuJoCo order, dt, fell, cmd, v_b, w_b, tau, qd
  score (CPU, MuJoCo on the pinned MJCF):
    python -m AMP.eval score DIR_OR_FILES... [--contact height --h 0.02] [--out table.csv]
      works on AMP rollouts AND on ReActor rollout files (qpos (T,36) + dt): ReActor's files are only READ, and
      both are scored with the same robot-own contact mask.

Shared (primary) metrics: ground/self penetration (share > 1 cm, mean depth), foot sliding, foot floating, falls.
Contact mask: robot-own, mode "height" = foot gap < h (PROVISIONAL: the threshold is AMP ADR 0001's open question).
AMP-only (secondary, AMP rollouts only): command tracking error, mechanical cost of transport.
"""
import argparse
import csv
import sys
from pathlib import Path

import mujoco
import numpy as np

from AMP.third_party.pin import HERE as TP, WS, check
from AMP.third_party.reactor import metrics
from AMP.third_party.reactor.probe import probe

SCENE = TP / "g1/scene.xml"
G = 9.81


def robot_contact(gap, foot_xy, fps, mode="height", h=0.02, v=0.3):
    """Robot-own contact mask (T,2) from the probe's foot gap (T,2) [m] and foot xy (T,2,2).
    height: gap < h.  height_speed: gap < h and horizontal foot speed < v (like ReActor's reference_contact)."""
    c = gap < h
    if mode == "height_speed":
        c &= np.linalg.norm(np.gradient(foot_xy, axis=0), axis=-1) * fps < v
    elif mode != "height":
        raise ValueError(mode)
    return c


def score_qpos(model, data, Q, dt, mode="height", h=0.02, v=0.3):
    fps = 1.0 / dt
    ground, self_pen, xy, gap = probe(model, data, Q)
    contact = robot_contact(gap, xy, fps, mode, h, v)
    return metrics.table(ground, self_pen, xy, gap, contact, fps)


def secondary(z, mass):
    """AMP-only: command tracking error and mechanical cost of transport (if the rollout has them)."""
    out = {}
    if "cmd" in z.files:
        out["err_v_xy"] = float(np.linalg.norm(z["cmd"][:, :2] - z["v_b"][:, :2], axis=-1).mean())
        out["err_w_z"] = float(np.abs(z["cmd"][:, 2] - z["w_b"][:, 2]).mean())
    if "tau" in z.files:
        power = np.abs(z["tau"] * z["qd"]).sum(-1)
        speed = np.linalg.norm(z["v_b"][:, :2], axis=-1)
        out["cot"] = float(power.mean() / (mass * G * max(speed.mean(), 1e-3)))
    return out


def score(paths, mode="height", h=0.02, v=0.3):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mass = float(model.body_subtreemass[1])
    rows = []
    for p in paths:
        z = np.load(p)
        Q = z["qpos"]
        row = dict(file=str(p), frames=len(Q), fell=bool(z["fell"]) if "fell" in z.files else None)
        if len(Q) >= 3:
            dt = float(z["dt"]) if "dt" in z.files else 1.0 / float(z["fps"])   # IK clips store fps
            row |= score_qpos(model, data, Q, dt, mode, h, v)
        row |= secondary(z, mass)
        rows.append(row)
    return rows


def expand(args):
    out = []
    for a in args:
        p = Path(a)
        out += sorted(p.glob("*.npz")) if p.is_dir() else [p]
    return out


def rollout(a, rest):
    """Run the trained policy on a grid of commands (vx x wz, `repeats` envs each); one episode per env, recorded
    until its first termination."""
    import torch
    from isaaclab.app import add_launcher_args, launch_simulation
    from rsl_rl.runners import OnPolicyRunner
    from AMP.core.features import quat_xyzw_to_wxyz
    from AMP.sim.isaaclab.g1_amp_env import G1AmpEnvCfg, make_env
    from AMP.train import MOTION, train_cfg

    cmds = torch.tensor([[vx, 0.0, wz] for vx in a.vx for wz in a.wz])
    cmds = cmds.repeat(a.repeats, 1)
    lp = argparse.ArgumentParser()
    add_launcher_args(lp)
    cfg = G1AmpEnvCfg()
    cfg.motion_file = a.motion or str(MOTION)
    cfg.cmd_resample_s = 1e9                         # fixed command per episode
    cfg.episode_length_s = a.seconds + 1.0
    cfg.seed = a.seed
    with launch_simulation(cfg, lp.parse_args(rest)):
        env, venv = make_env(cfg, len(cmds))
        runner = OnPolicyRunner(venv, train_cfg(24, 100), log_dir=None, device=env.device)
        runner.load(a.checkpoint)
        policy = runner.get_inference_policy(device=env.device)
        obs = venv.get_observations()
        env.cmd[:] = cmds.to(env.device)
        T, N = int(a.seconds / 0.02), len(cmds)
        rec = {k: [] for k in ("qpos", "v_b", "w_b", "tau", "qd")}
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        fell = torch.zeros(N, dtype=torch.bool, device=env.device)
        n_alive = torch.zeros(N, dtype=torch.long, device=env.device)
        with torch.inference_mode():
            for _ in range(T):
                obs = venv.step(policy(obs))[0]
                d = env.robot.data
                done = env.reset_buf.bool()
                fell |= alive & env.reset_terminated
                alive &= ~done
                n_alive += alive.long()
                pos = d.root_link_pos_w.torch - env.scene.env_origins
                quat = quat_xyzw_to_wxyz(d.root_link_quat_w.torch)
                q = d.joint_pos.torch[:, env.mj2il]
                _, R = env._base()
                Rt = R.transpose(1, 2)
                rec["qpos"].append(torch.cat([pos, quat, q], -1))
                rec["v_b"].append((Rt @ d.root_link_lin_vel_w.torch[..., None])[..., 0])
                rec["w_b"].append((Rt @ d.root_link_ang_vel_w.torch[..., None])[..., 0])
                rec["tau"].append(d.applied_torque.torch[:, env.mj2il])
                rec["qd"].append(d.joint_vel.torch[:, env.mj2il])
        rec = {k: torch.stack(v, 1).cpu().numpy() for k, v in rec.items()}
    out = WS / "AMP/outputs/eval" / Path(a.checkpoint).parent.name / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(N):
        n = int(n_alive[i])                          # frames before the first termination (after it: reset state)
        cmd = np.repeat(cmds[i:i + 1].numpy(), n, 0)
        np.savez(out / f"{i:03d}.npz", qpos=rec["qpos"][i, :n], dt=0.02, fell=bool(fell[i]), cmd=cmd,
                 **{k: rec[k][i, :n] for k in ("v_b", "w_b", "tau", "qd")})
    print(f"{N} rollouts -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollout")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--motion")
    r.add_argument("--seconds", type=float, default=10.0)
    r.add_argument("--repeats", type=int, default=4)
    r.add_argument("--vx", type=float, nargs="+", default=[0.0, 0.5, 1.0], help="commanded forward speeds [m/s]")
    r.add_argument("--wz", type=float, nargs="+", default=[-0.5, 0.0, 0.5], help="commanded yaw rates [rad/s]")
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("paths", nargs="+")
    s.add_argument("--contact", choices=["height", "height_speed"], default="height")
    s.add_argument("--h", type=float, default=0.02)
    s.add_argument("--v", type=float, default=0.3)
    s.add_argument("--out")
    a, rest = ap.parse_known_args()
    check()
    if a.cmd == "rollout":
        rollout(a, rest)
        return
    if rest:
        ap.error(f"unrecognized arguments: {rest}")
    rows = score(expand(a.paths), a.contact, a.h, a.v)
    print(f"contact mask: robot-own, {a.contact}, h = {a.h} m"
          + (f", v = {a.v} m/s" if a.contact == "height_speed" else "") + "  (PROVISIONAL, AMP ADR 0001)")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(open(a.out, "w", newline="") if a.out else sys.stdout, keys)
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
