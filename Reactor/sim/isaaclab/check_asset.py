"""First run on the workstation: is the Isaac Lab G1 the same robot as the MuJoCo G1? (ADR 0009, check before training)

  python -m Reactor.sim.isaaclab.check_asset [--envs 4096] [--device cuda:0]

1. names: joints and paired bodies found (the env asserts this when it is built)
2. mass: total mass vs MuJoCo (33.34 kg)
3. FK: same IK pose written into both simulators -> paired body positions / orientations should agree to ~mm / ~deg
4. standing: hold q_stand for 2 s from the stand pose -> pelvis height in both (PD gains and contacts)
5. speed: zero-action env steps per second with --envs robots (replaces the 50-100 k/s estimate in ADR 0009)
"""
import argparse
import time

import mujoco
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from Reactor.sim.mujoco.g1 import body_ids
from Reactor.train import clip_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--clip", default="07_01")
    add_launcher_args(ap)
    a = ap.parse_args()
    from Reactor.sim.isaaclab.g1_tracking_env import NJ, G1TrackingEnvCfg, make_env, quat_xyzw_to_mat
    cfg = G1TrackingEnvCfg()
    with launch_simulation(cfg, a):
        env, venv = make_env(cfg, [clip_path(a.clip)], a.envs)
        robot, m, d = env.robot, env.mj_model, env.mj_data
        print(f"1. names ok: {NJ} joints, {len(env.bodies)} paired bodies")
        print(f"2. mass: Isaac {robot.data.body_mass.torch[0].sum():.2f} kg, MuJoCo {m.body_subtreemass[1]:.2f} kg")

        # 3. FK at an IK frame
        f = env.clips[0]["T"] // 2
        env.fixed_start = f
        env._reset_idx(None)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=0.0)
        sx, sR = env._sim_state()
        d.qpos[:] = env.clips[0]["Q"][f]
        mujoco.mj_kinematics(m, d)
        b = body_ids(m)
        mx = torch.tensor(d.xpos[b], dtype=torch.float32, device=env.device)
        mR = torch.tensor(d.xmat[b].reshape(-1, 3, 3), dtype=torch.float32, device=env.device)
        dp = (sx[0] - mx).norm(dim=-1)
        dr = torch.rad2deg(torch.acos(((sR[0] * mR).sum((-1, -2)) - 1).div(2).clamp(-1, 1)))
        print(f"3. FK at frame {f}: position diff max {dp.max() * 1000:.1f} mm, orientation diff max {dr.max():.2f} deg")

        # 4. standing on q_stand for 2 s (no policy, no wrench)
        N = env.num_envs
        root = torch.zeros(N, 7, device=env.device)
        root[:, 2], root[:, 6] = 0.79, 1.0
        root[:, :3] += env.scene.env_origins
        robot.write_root_link_pose_to_sim_index(root_pose=root)
        robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=env.device))
        q = env.q_stand.expand(N, NJ)[:, env.il2mj].contiguous()
        robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
        robot.actuators.target_command.set_position_index(value=q)
        robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=torch.zeros(N, 1, 3, device=env.device), torques=torch.zeros(N, 1, 3, device=env.device),
            body_ids=env.bodies[:1], is_global=True)
        for _ in range(int(2.0 / env.physics_dt)):
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        z_isaac = robot.data.root_link_pos_w.torch[:, 2].mean().item()
        mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
        d.ctrl[:] = m.key("stand").qpos[7:]
        for _ in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        print(f"4. standing 2 s: pelvis z Isaac {z_isaac:.3f} m, MuJoCo {d.qpos[2]:.3f} m (start 0.790)")

        # 5. speed
        env.fixed_start = None
        venv.reset()
        zero = torch.zeros(N, NJ + 6, device=env.device)
        for _ in range(10):
            venv.step(zero)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(100):
            venv.step(zero)
        torch.cuda.synchronize()
        print(f"5. speed: {N * 100 / (time.time() - t):,.0f} env steps/s with {N} envs")


if __name__ == "__main__":
    main()
