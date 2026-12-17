"""Setup check for ANYmal C (no training, no retargeting yet): does the Menagerie MJCF load and behave the same in
MuJoCo and in Isaac Lab (Newton/MJWarp, kitless)?  Run `python -m Reactor.sim.isaaclab.convert_usd anymal_c` once first.

  python -m Reactor.sim.isaaclab.check_anymal [--envs 16]

1. names and mass in both simulators
2. standing: hold config.STAND for 2 s -> base height and joint error in both
3. step response: all HFE targets +0.3 rad, base held 1 m up by a force = weight (no contact) -> HFE angle in both
"""
import argparse

import mujoco
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
import isaaclab.sim as sim_utils

from Reactor.core.motion import WS
from Reactor.robots.anymal_c.config import JOINTS
from Reactor.robots.anymal_c.config import STAND4 as STAND, STAND4_HEIGHT as STAND_HEIGHT
from Reactor.sim.isaaclab.assets import anymal_c_cfg

DT = 0.02


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0))
    robot = anymal_c_cfg(four_legs=True)


@configclass
class EnvCfg(DirectRLEnvCfg):                       # same physics settings as the G1 env
    episode_length_s = 1000.0
    decimation = 4
    action_space = 12
    observation_space = 1
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=DT / 4, render_interval=4, physics=NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=300, nconmax=80, cone="pyramidal", integrator="implicitfast", impratio=1),
        num_substeps=2))
    scene: SceneCfg = SceneCfg(num_envs=16, env_spacing=4.0, replicate_physics=True)


class Env(DirectRLEnv):
    def _setup_scene(self):
        self.robot = self.scene["robot"]

    def _pre_physics_step(self, actions):
        pass

    def _apply_action(self):
        pass

    def _get_observations(self):
        return {"policy": torch.zeros(self.num_envs, 1, device=self.device)}

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self):
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z


def mj_run(m, d, z, q, target, seconds, gravity=True):
    mujoco.mj_resetData(m, d)
    d.qpos[2], d.qpos[7:], d.ctrl[:] = z, q, target
    if not gravity:                                       # hold the base with a force equal to the weight (as Isaac)
        d.xfrc_applied[1, 2] = m.body_subtreemass[1] * 9.81
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)
    return d.qpos.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=16)
    add_launcher_args(ap)
    a = ap.parse_args()
    cfg = EnvCfg()
    cfg.scene.num_envs = a.envs
    m = mujoco.MjModel.from_xml_path(str(WS / "Reactor/robots/anymal_c/scene.xml"))
    d = mujoco.MjData(m)
    q_stand = np.array([STAND[j] for j in JOINTS])
    with launch_simulation(cfg, a):
        env = Env(cfg)
        robot, N, dev = env.robot, env.num_envs, env.device
        il = list(robot.joint_names)
        assert sorted(il) == sorted(JOINTS), il
        il2mj = [JOINTS.index(n) for n in il]             # Isaac joint i = MuJoCo joint il2mj[i]
        print(f"1. names ok: {len(il)} joints, bodies {len(robot.body_names)}; mass Isaac "
              f"{robot.data.body_mass.torch[0].sum():.2f} kg, MuJoCo {m.body_subtreemass[1]:.2f} kg")

        def isaac_run(z, q, target, seconds, gravity=True):
            root = torch.zeros(N, 7, device=dev)
            root[:, 2], root[:, 5] = z, 1.0               # xyzw: yaw 180 deg, as the MJCF base
            root[:, :3] += env.scene.env_origins
            robot.write_root_link_pose_to_sim_index(root_pose=root)
            robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
            qi = torch.tensor(q[il2mj], dtype=torch.float32, device=dev).expand(N, -1).contiguous()
            ti = torch.tensor(target[il2mj], dtype=torch.float32, device=dev).expand(N, -1).contiguous()
            robot.write_joint_state_to_sim_index(position=qi, velocity=torch.zeros_like(qi))
            robot.actuators.target_command.set_position_index(value=ti)
            if not gravity:                               # hold the base with a force equal to the weight
                w = robot.data.body_mass.torch[0].sum() * 9.81
                f = torch.zeros(N, 1, 3, device=dev); f[..., 2] = w
                robot.permanent_wrench_composer.set_forces_and_torques_index(
                    forces=f, torques=torch.zeros(N, 1, 3, device=dev), body_ids=[0], is_global=True)
            for _ in range(int(round(seconds / env.physics_dt))):
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(dt=env.physics_dt)
            qj = robot.data.joint_pos.torch[0].cpu().numpy()
            out = np.empty(12); out[il2mj] = qj
            return robot.data.root_link_pos_w.torch[0, 2].item() - env.scene.env_origins[0, 2].item(), out

        z_i, q_i = isaac_run(STAND_HEIGHT, q_stand, q_stand, 2.0)
        qm = mj_run(m, d, STAND_HEIGHT, q_stand, q_stand, 2.0)
        print(f"2. standing 2 s: base z Isaac {z_i:.3f} m, MuJoCo {qm[2]:.3f} m (start {STAND_HEIGHT}); "
              f"max joint error Isaac {np.abs(q_i - q_stand).max():.3f}, MuJoCo {np.abs(qm[7:] - q_stand).max():.3f} rad")

        tgt = q_stand.copy(); tgt[1::3] += 0.3
        for sec in (0.04, 0.1, 0.3):
            _, q_i = isaac_run(1.0, q_stand, tgt, sec, gravity=False)
            qm = mj_run(m, d, 1.0, q_stand, tgt, sec, gravity=False)
            print(f"3. HFE step +0.3 rad after {sec} s, base held by a force = weight: HFE moved Isaac "
                  f"{np.round(q_i[1::3] - q_stand[1::3], 3)}, MuJoCo {np.round(qm[7:][1::3] - q_stand[1::3], 3)} rad")

if __name__ == "__main__":
    main()
