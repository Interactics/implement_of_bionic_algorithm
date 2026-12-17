"""G1 AMP env on Isaac Lab 3.0 (DirectRLEnv, Newton/MJWarp, GPU), AMP ADR 0001. UNTESTED on Isaac Sim so far.

MDP
  command   c = (v*_x, v*_y, w*_z) ~ U(ranges), resampled every cmd_resample_s and at reset
  action    29 joint PD setpoints q* = q_stand + 0.5 a (no root wrench)
  obs (96)  base angular velocity (base frame) | projected gravity | command | q - q_stand | qd | last action
  reward    task reward r_g only (AMP/core/reward.py); the style reward and the mix are added by AMP/amp_wrapper.py
  start     reference state initialization (RSI) from the AMP motion file, random heading
  end       base below term_height, base tilted (projected gravity z > term_gravity_z), non-finite state, time-out
  extras["amp_obs"] (N, 160) = (s, s'): s = features before this step, s' = features after the physics step and
            BEFORE any reset, so the pair of a terminated env is a real transition (not reset state).
Joints are handled in MuJoCo order inside (index maps to Isaac Lab order), as in the motion file.
"""
import math

import torch

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.sim import SimulationCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
import isaaclab.sim as sim_utils

from AMP.core import reward as rw
from AMP.core.features import (DIM as FEAT_DIM, EE_BODIES, NJ, quat_mul_wxyz, quat_wxyz_to_mat, quat_wxyz_to_xyzw,
                               quat_xyzw_to_wxyz, state_features)
from AMP.core.motion_lib import MotionLib, default_states, mix_rsi
from AMP.sim.isaaclab.g1 import ROOT_HEIGHT, g1_cfg, joint_table

DT = 0.02
ACTION_SCALE = 0.5
OBS_DIM = 3 + 3 + 3 + NJ + NJ + NJ   # 96


@configclass
class G1AmpSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0))
    robot = g1_cfg()


@configclass
class G1AmpEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20.0
    decimation = 4                              # 4 x 5 ms = 20 ms control
    action_space = NJ
    observation_space = OBS_DIM
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=DT / 4, render_interval=4, physics=NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=300, nconmax=80, cone="pyramidal", integrator="implicitfast", impratio=1),
        num_substeps=2))
    scene: G1AmpSceneCfg = G1AmpSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)
    motion_file: str = ""
    cmd_vx: tuple = (0.0, 1.2)                  # AMP ADR 0001
    cmd_vy: tuple = (-0.3, 0.3)
    cmd_wz: tuple = (-1.0, 1.0)
    cmd_resample_s: float = 10.0
    action_clip: float = 5.0
    term_height: float = 0.45                   # pelvis height [m]
    term_gravity_z: float = -0.5                # projected gravity z above this = tilted more than 60 deg
    task_reward_form: str = "abs"               # "abs" (pilot 1) | "squared" (authors' code), AMP/core/reward.py
    task_sigma: float = 0.25
    rsi_prob: float = 1.0                       # else start from the MJCF stand pose (authors' 0.85 is unused there)


class G1AmpEnv(DirectRLEnv):
    cfg: G1AmpEnvCfg

    def __init__(self, cfg: G1AmpEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        dev, N = self.device, self.num_envs
        names, *_, q_stand, (lo, hi) = joint_table()
        jid, jn = self.robot.find_joints(names, preserve_order=True)
        assert list(jn) == names and self.robot.num_joints == NJ, f"joints differ from the MJCF: {self.robot.joint_names}"
        self.mj2il = torch.tensor(jid, device=dev)          # x_il[:, mj2il] = x in MuJoCo order
        self.il2mj = torch.argsort(self.mj2il)              # x_mj[:, il2mj] = x in Isaac Lab order
        bid, _ = self.robot.find_bodies(EE_BODIES, preserve_order=True)
        self.ee_ids = torch.tensor(bid, device=dev)
        self.q_stand = torch.tensor([q_stand[n] for n in names], device=dev)
        self.ctrl_lo, self.ctrl_hi = torch.tensor(lo, device=dev), torch.tensor(hi, device=dev)
        self.motion = MotionLib(cfg.motion_file, device=dev)
        assert self.motion.joint_names == names, "motion file joint order differs from the MJCF"
        self.cmd = torch.zeros(N, 3, device=dev)
        self.cmd_timer = torch.zeros(N, device=dev)
        self.actions = torch.zeros(N, NJ, device=dev)
        self.amp_s = torch.zeros(N, FEAT_DIM, device=dev)
        self.amp_s_next = torch.zeros_like(self.amp_s)
        self.bad = torch.zeros(N, dtype=torch.bool, device=dev)

    # --- state ------------------------------------------------------------------------------------------------
    def _base(self):
        d = self.robot.data
        pos = d.root_link_pos_w.torch - self.scene.env_origins
        R = quat_wxyz_to_mat(quat_xyzw_to_wxyz(d.root_link_quat_w.torch))
        return pos, R

    def _features(self):
        d = self.robot.data
        pos, R = self._base()
        ee = d.body_link_pos_w.torch[:, self.ee_ids] - self.scene.env_origins[:, None]
        return state_features(pos, R, d.root_link_lin_vel_w.torch, d.root_link_ang_vel_w.torch,
                              d.joint_pos.torch[:, self.mj2il], d.joint_vel.torch[:, self.mj2il], ee)

    def _resample_cmd(self, ids):
        n = len(ids)
        u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(n, device=self.device)
        self.cmd[ids] = torch.stack([u(self.cfg.cmd_vx), u(self.cfg.cmd_vy), u(self.cfg.cmd_wz)], -1)
        self.cmd_timer[ids] = 0.0

    # --- DirectRLEnv hooks ------------------------------------------------------------------------------------
    def _pre_physics_step(self, actions):
        self.actions = torch.nan_to_num(actions).clamp(-self.cfg.action_clip, self.cfg.action_clip)
        q_tgt = (self.q_stand + ACTION_SCALE * self.actions).clamp(self.ctrl_lo, self.ctrl_hi)
        self.robot.actuators.target_command.set_position_index(value=q_tgt[:, self.il2mj])

    def _apply_action(self):
        pass                                     # targets are buffered; write_data_to_sim applies them

    def _get_dones(self):
        d = self.robot.data
        self.amp_s_next = self._features()       # s' before any reset (pairs of terminated envs stay real)
        pos, R = self._base()
        self.bad = ~torch.isfinite(self.amp_s_next).all(-1)
        fell = (pos[:, 2] < self.cfg.term_height) | (-R[:, 2, 2] > self.cfg.term_gravity_z) | self.bad
        self.cmd_timer += DT
        due = (self.cmd_timer >= self.cfg.cmd_resample_s).nonzero().flatten()
        if len(due):
            self._resample_cmd(due)
        return fell, (self.episode_length_buf >= self.max_episode_length) & ~fell

    def _get_rewards(self):
        d = self.robot.data
        _, R = self._base()
        Rt = R.transpose(1, 2)
        v_b = (Rt @ d.root_link_lin_vel_w.torch[..., None])[..., 0]
        w_b = (Rt @ d.root_link_ang_vel_w.torch[..., None])[..., 0]
        r_g = torch.nan_to_num(rw.task_reward(self.cmd, v_b, w_b, sigma_v=self.cfg.task_sigma,
                                             sigma_w=self.cfg.task_sigma, form=self.cfg.task_reward_form))
        r_g[self.reset_terminated] = 0.0
        ok = ~self.bad
        self.extras["log"] = {
            "/task/r_g": r_g[ok].mean(),
            "/task/err_v_xy": (self.cmd[ok, :2] - v_b[ok, :2]).norm(dim=-1).mean(),
            "/task/err_w_z": (self.cmd[ok, 2] - w_b[ok, 2]).abs().mean(),
            "/task/fall_rate": self.reset_terminated.float().mean()}
        return r_g

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device).long()
        super()._reset_idx(env_ids)
        n = len(env_ids)
        s = mix_rsi(self.motion.sample_states(n), default_states(n, ROOT_HEIGHT, self.q_stand, self.device),
                    self.cfg.rsi_prob)
        # random heading: rotate the reference root (pose and velocities) about world z
        yaw = (torch.rand(n, device=self.device) * 2 - 1) * math.pi
        qz = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        Rz = quat_wxyz_to_mat(qz)
        rot = lambda v: (Rz @ v[..., None])[..., 0]
        pos = s["root_pos"].clone()
        pos[:, :2] = 0.0                                          # start at the env origin, keep the clip's height
        quat = quat_mul_wxyz(qz, s["root_quat_wxyz"])
        root = torch.cat([pos + self.scene.env_origins[env_ids], quat_wxyz_to_xyzw(quat)], -1)
        vel = torch.cat([rot(s["lin_vel_w"]), rot(s["ang_vel_w"])], -1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.robot.write_joint_state_to_sim_index(position=s["q"][:, self.il2mj], velocity=s["qd"][:, self.il2mj],
                                                  env_ids=env_ids)
        self.actions[env_ids] = ((s["q"] - self.q_stand) / ACTION_SCALE).clamp(-self.cfg.action_clip,
                                                                                self.cfg.action_clip)
        self._resample_cmd(env_ids)

    def _get_observations(self):
        d = self.robot.data
        _, R = self._base()
        feat = self._features()                 # after resets: s of the next transition
        self.extras["amp_obs"] = torch.cat([self.amp_s, self.amp_s_next], -1)
        self.amp_s = feat
        obs = torch.cat([d.root_link_ang_vel_b.torch, -R.transpose(1, 2)[:, :, 2], self.cmd,
                         d.joint_pos.torch[:, self.mj2il] - self.q_stand, d.joint_vel.torch[:, self.mj2il],
                         self.actions], -1)
        return {"policy": torch.nan_to_num(obs).clamp(-100, 100)}


def make_env(cfg, num_envs):
    """Call inside isaaclab.app.launch_simulation(cfg, ...). -> (env, rsl_rl-wrapped env)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    cfg.scene.num_envs = num_envs
    env = G1AmpEnv(cfg)
    return env, RslRlVecEnvWrapper(env)
