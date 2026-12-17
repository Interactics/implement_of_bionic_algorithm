"""Rollouts of a port checkpoint (authors' model_<it>.pt) in our G1 env, recorded exactly like AMP/eval.py rollout,
so `python -m AMP.eval score` and `AMP.viz video` apply unchanged. Needs Isaac Sim (GPU).

  python -m AMP_hw.g1.eval_rollout --checkpoint AMP_hw/outputs/runs/hw_g1_seed1/model_2000.pt \
      --vx 0.4 0.8 1.2 --wz 0 --repeats 4 --seconds 10
  -> AMP_hw/outputs/eval/<run>/rollouts/NNN.npz  (qpos, v_b, w_b, tau, qd, dt, fell, cmd)

The checkpoint is read with torch.load(weights_only=False): it pickles their Normalizer object (our own file).
"""
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--motion")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--vx", type=float, nargs="+", default=[0.4, 0.8, 1.2])
    ap.add_argument("--wz", type=float, nargs="+", default=[0.0])
    ap.add_argument("--seed", type=int, default=0)
    a, rest = ap.parse_known_args()

    import torch
    from isaaclab.app import add_launcher_args, launch_simulation
    from AMP.core.features import quat_xyzw_to_wxyz
    from AMP_hw.g1 import runner as hw_runner
    from AMP_hw.g1.adapter import TheirG1Env
    from AMP_hw.train_g1 import MOTION, env_cfg

    cmds = torch.tensor([[vx, 0.0, wz] for vx in a.vx for wz in a.wz]).repeat(a.repeats, 1)
    lp = argparse.ArgumentParser()
    add_launcher_args(lp)
    a.motion = a.motion or str(MOTION)
    cfg = env_cfg(a)
    cfg.cmd_resample_s = 1e9                         # fixed command per episode
    cfg.episode_length_s = a.seconds + 1.0
    with launch_simulation(cfg, lp.parse_args(rest)):
        from AMP.sim.isaaclab.g1_amp_env import G1AmpEnv
        cfg.scene.num_envs = len(cmds)
        env = G1AmpEnv(cfg)
        venv = TheirG1Env(env)
        runner = hw_runner.AMPOnPolicyRunner(venv, hw_runner.train_cfg(a.motion), log_dir=None, device=env.device)
        ck = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
        runner.alg.actor_critic.load_state_dict(ck["model_state_dict"])
        policy = runner.get_inference_policy(device=env.device)
        env.cmd[:] = cmds.to(env.device)
        obs, _ = venv.reset()
        env.cmd[:] = cmds.to(env.device)             # reset resamples commands; set them again
        obs, _ = venv._obs()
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
    out = HERE / "outputs/eval" / Path(a.checkpoint).parent.name / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(N):
        n = int(n_alive[i])
        cmd = np.repeat(cmds[i:i + 1].numpy(), n, 0)
        np.savez(out / f"{i:03d}.npz", qpos=rec["qpos"][i, :n], dt=0.02, fell=bool(fell[i]), cmd=cmd,
                 **{k: rec[k][i, :n] for k in ("v_b", "w_b", "tau", "qd")})
    print(f"{N} rollouts -> {out}")


if __name__ == "__main__":
    main()
