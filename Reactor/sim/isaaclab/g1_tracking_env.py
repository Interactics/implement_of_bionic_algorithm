"""S2/S3 tracking env on Isaac Lab 3.0 (DirectRLEnv, Newton/MJWarp, GPU): port of sim/mujoco/tracking_env.py (ADR 0009).

Same MDP as the Mac: action 35 = 29 joint PD setpoints (q_stand + 0.5 a) + root wrench with deadband; observation 391
(eq. 20 + targets g_{t+1}, g_{t+10}); reward core/reward.py (Tab. 1); adaptive clip sampling.
Start (cfg.init, ADR 0010): "rsi" = S1b IK pose at a random frame, psi = 1 (ADR 0007 deviation); "paper" = the paper's
learned initialization (Sec. 6): root = source root at a random frame, joints ~ N(T-pose, sigma^2), velocities 0, and
the phase psi ramps 0 -> 1 over cfg.psi_time while the reference is paused; body tracking terms and the wrench penalty
are scaled by psi, steps with psi < 1 are left out of the S3 batch D, and termination is off while psi < 1.
Everything inside the env is kept in **MuJoCo joint order and MuJoCo frames** (quaternion xyzw from Isaac Lab is turned
into rotation matrices here), so a policy trained here runs unchanged in sim/mujoco/eval_tracking.py (sim-to-sim check).
S3 hooks (record, take_batch, set_params, refresh_ik, clips[k]["c"], p) match the MuJoCo env, so train.py's ttsa()
callback works for both backends.
ADR 0011: actions clipped (ACT_CLIP), observations cleaned and clipped (OBS_CLIP), and an env whose state is non-finite
or runs away (RUNAWAY) fails at once, so an MJWarp blow-up never reaches the observation normalizer; set_params also
recomputes z_nom(p).

Checks: check_port.py (env math vs the MuJoCo env, no simulator), check_asset.py (names, mass, FK, standing),
check_dynamics.py (same actions in both simulators; one known difference, torque-saturated joints, see its docstring).
"""
import mujoco
import numpy as np
import torch

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
import isaaclab.sim as sim_utils

from Reactor.core import reference as ref
from Reactor.core import reward as rw
from Reactor.core.motion import WS
from Reactor.robots.active import FEET, MASS, PAIRS, ROOT_HEIGHT, ROOT_QUAT, SUFFIX, TPOSE
from Reactor.sim.isaaclab.assets import mujoco_joint_table, robot_cfg
from Reactor.sim.mujoco import ik
from Reactor.sim.mujoco.g1 import build_reference, feet_spec, load
from Reactor.sim.mujoco.show_reference import clip_name
from Reactor.sim.mujoco.tracking_env import (ACT_CLIP, DEADBAND, DT, F_SCALE, JOINT_SCALE, LOOKAHEAD, OBS_CLIP,
                                             RUNAWAY, T_SCALE, TERM_ORI, TERM_POS, TORSO)

NJ = len(mujoco_joint_table()[0])               # 29 (G1), 12 (ANYmal C)
OBS_DIM = 1 + 3 + 3 + 3 + NJ + NJ + 2 * (NJ + 6) + 1 + len(LOOKAHEAD) * len(PAIRS) * (3 + 6)   # G1: 391


@configclass
class G1TrackingSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0))
    robot = robot_cfg()                          # ponytail: no light, training runs headless


@configclass
class G1TrackingEnvCfg(DirectRLEnvCfg):
    episode_length_s = 10.0                     # same cap as the Mac env
    decimation = 4                              # 4 x 5 ms = DT (20 ms control)
    action_space = NJ + 6
    observation_space = OBS_DIM
    state_space = 0
    # ponytail: MJWarp like the Mac's MuJoCo (implicitfast). 2 substeps -> 2.5 ms, close to the Mac's 2 ms.
    # njmax/nconmax are per-env contact budgets: raise them if MJWarp warns about overflow.
    sim: SimulationCfg = SimulationCfg(dt=DT / 4, render_interval=4, physics=NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=300, nconmax=80, cone="pyramidal", integrator="implicitfast", impratio=1),
        num_substeps=2))
    scene: G1TrackingSceneCfg = G1TrackingSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)
    clips: list = []                            # paths of the AMASS clips (set by make_env)
    max_batch: int = 16384                      # S3: cap on |D| per iteration (random subsample, keeps the CPU step fast)
    init: str = "rsi"                           # "rsi" (ADR 0007) or "paper" (learned init with phase psi, ADR 0010)
    psi_time: float = 1.0                       # paper init: seconds for psi 0 -> 1 (not given in the paper)
    init_sigma: float = 0.1                     # paper init: joint noise around the T-pose [rad] (not given in the paper)
    grounded_start: bool = False                # start only at frames where the source's lower foot is near the floor
    ground_tol: float = 0.10                    # grounded = lower ankle frame within this of its standing height [m]; walks lift the ankle up to 8 cm in stance (toe-off)


def quat_xyzw_to_mat(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat_xyzw(R):
    """(N,3,3) -> (N,4) xyzw, Shepperd's method (batched, branch by largest diagonal term)."""
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.zeros(R.shape[0], 4, device=R.device, dtype=R.dtype)
    c0 = t > 0
    c1 = ~c0 & (m[:, 0, 0] >= m[:, 1, 1]) & (m[:, 0, 0] >= m[:, 2, 2])
    c2 = ~c0 & ~c1 & (m[:, 1, 1] >= m[:, 2, 2])
    c3 = ~c0 & ~c1 & ~c2
    s0 = (t[c0] + 1).clamp(min=1e-12).sqrt() * 2
    q[c0] = torch.stack([(m[c0, 2, 1] - m[c0, 1, 2]) / s0, (m[c0, 0, 2] - m[c0, 2, 0]) / s0,
                         (m[c0, 1, 0] - m[c0, 0, 1]) / s0, 0.25 * s0], -1)
    s1 = (1 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2]).clamp(min=1e-12).sqrt() * 2
    q[c1] = torch.stack([0.25 * s1, (m[c1, 0, 1] + m[c1, 1, 0]) / s1, (m[c1, 0, 2] + m[c1, 2, 0]) / s1,
                         (m[c1, 2, 1] - m[c1, 1, 2]) / s1], -1)
    s2 = (1 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2]).clamp(min=1e-12).sqrt() * 2
    q[c2] = torch.stack([(m[c2, 0, 1] + m[c2, 1, 0]) / s2, 0.25 * s2, (m[c2, 1, 2] + m[c2, 2, 1]) / s2,
                         (m[c2, 0, 2] - m[c2, 2, 0]) / s2], -1)
    s3 = (1 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1]).clamp(min=1e-12).sqrt() * 2
    q[c3] = torch.stack([(m[c3, 0, 2] + m[c3, 2, 0]) / s3, (m[c3, 1, 2] + m[c3, 2, 1]) / s3, 0.25 * s3,
                         (m[c3, 1, 0] - m[c3, 0, 1]) / s3], -1)
    return q / q.norm(dim=-1, keepdim=True)


def deadband(a, d=DEADBAND):
    return torch.sign(a) * (a.abs() - d).clamp(min=0)


class G1TrackingEnv(DirectRLEnv):
    cfg: G1TrackingEnvCfg

    def __init__(self, cfg: G1TrackingEnvCfg, render_mode=None, **kwargs):
        self.mj_model, self.mj_data = load()     # CPU MuJoCo: references, IK start poses (same code as the Mac)
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        dev, N = self.device, self.num_envs

        names, *_, q_stand = mujoco_joint_table()
        jid, jn = self.robot.find_joints(names, preserve_order=True)
        assert list(jn) == names and self.robot.num_joints == NJ, f"joints differ from the MJCF: {self.robot.joint_names}"
        self.mj2il = torch.tensor(jid, device=dev)                 # q_il[:, mj2il] = q in MuJoCo order
        self.il2mj = torch.argsort(self.mj2il)                     # q_mj[:, il2mj] = q in Isaac Lab order
        bid, _ = self.robot.find_bodies([b for _, b in PAIRS], preserve_order=True)
        self.bodies = torch.tensor(bid, device=dev)
        self.q_stand = torch.tensor([q_stand[n] for n in names], device=dev)
        self.q_nom = torch.tensor([TPOSE.get(n, 0.0) for n in names], device=dev)   # paper's nominal config (T-pose)
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, np.array(ROOT_QUAT))
        self.R0T = torch.tensor(R0.reshape(3, 3).T, device=dev, dtype=torch.float32)  # ADR 0013: heading = yaw of R R0^T
        self.paper = cfg.init == "paper"
        self.n_psi = max(1, round(cfg.psi_time / DT)) if self.paper else 0         # steps with psi < 1
        lo, hi = self.mj_model.actuator_ctrlrange.T
        self.ctrl_lo, self.ctrl_hi = torch.tensor(lo, device=dev).float(), torch.tensor(hi, device=dev).float()
        jr = self.mj_model.jnt_range[self.mj_model.actuator_trnid[:, 0]]            # ADR 0013: ANYmal ctrl range is wider
        self.init_lo = torch.maximum(self.ctrl_lo, torch.tensor(jr[:, 0], device=dev).float())
        self.init_hi = torch.minimum(self.ctrl_hi, torch.tensor(jr[:, 1], device=dev).float())

        self.clips = []
        for clip in cfg.clips:
            m, cal, g, z_nom, xt = build_reference(clip, self.mj_model, self.mj_data)
            f = WS / f"Reactor/outputs/s1b_ik{SUFFIX}/{clip_name(clip)}/ik.npz"
            if not f.exists():
                raise FileNotFoundError(f"{f} missing: run `-m Reactor.sim.mujoco.kinematic_baseline {clip}` first")
            Q = np.load(f)["qpos"]
            low = g["x"][:, FEET, 2].min(1) - xt[FEET, 2].mean()       # lower foot above its standing height (p = 0)
            last = len(Q) - int(0.5 * m["fps"])                         # same 0.5 s margin as the uniform sampler
            pool = np.arange(max(last, 1))
            if cfg.grounded_start:                                      # no starts in flight phases (not in the paper)
                pool = pool[low[:len(pool)] <= cfg.ground_tol] if (low[:len(pool)] <= cfg.ground_tol).any() else pool
            h_feet, foot_off = feet_spec(self.mj_model, self.mj_data, xt)
            self.clips.append(dict(g=g, Q=Q, fps=m["fps"], T=len(Q), name=clip_name(clip), m=m, c=cal, z_nom=z_nom,
                                   h_feet=h_feet, foot_off=foot_off, pool=pool))
        K = len(self.clips)
        self.T = torch.tensor([c["T"] for c in self.clips], device=dev)
        self.fps = torch.tensor([c["fps"] for c in self.clips], device=dev, dtype=torch.float32)
        self.Tmax = int(self.T.max())
        self.n_pool = torch.tensor([len(c["pool"]) for c in self.clips], device=dev)
        self.pool = torch.zeros(K, self.Tmax, dtype=torch.long, device=dev)
        for j, c in enumerate(self.clips):
            self.pool[j, :len(c["pool"])] = torch.as_tensor(c["pool"], device=dev)
        self._upload_reference()
        self._upload_starts()
        self.p = ref.zero_params(len(PAIRS))
        self.record, self.D = False, []
        self.batch_rng = np.random.default_rng(cfg.seed)             # ADR 0012: S3 batch subsample follows --seed
        self.fails, self.episodes = torch.zeros(K, device=dev), torch.zeros(K, device=dev)
        self.fixed_start = None
        self.no_term = False                     # play.py --keep-going: never terminate, remember the first failure
        self.would_fail = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)

        self.clip_id = torch.zeros(N, dtype=torch.long, device=dev)
        self.t0 = torch.zeros(N, device=dev)
        self.a1 = torch.zeros(N, NJ + 6, device=dev)
        self.a2 = torch.zeros_like(self.a1)
        self.qvel_prev = torch.zeros(N, NJ, device=dev)
        self.actions = torch.zeros_like(self.a1)
        self.wrench = torch.zeros(N, 6, device=dev)
        self.act_lim = torch.tensor([ACT_CLIP[0]] * NJ + [ACT_CLIP[1]] * 6, device=dev)
        self.bad = torch.zeros(N, dtype=torch.bool, device=dev)      # blown-up envs this step (ADR 0011)

    # --- reference on the GPU (padded to the longest clip) ----------------------------------------------------
    def _pad(self, arrays):
        out = np.zeros((len(arrays), self.Tmax) + arrays[0].shape[1:], np.float32)
        for k, a in enumerate(arrays):
            out[k, :len(a)], out[k, len(a):] = a, a[-1]
        return torch.as_tensor(out, device=self.device)

    def _upload_reference(self):
        self.gx = self._pad([c["g"]["x"] for c in self.clips])                 # (K, Tmax, B, 3)
        self.gR = self._pad([c["g"]["R"] for c in self.clips])                 # (K, Tmax, B, 3, 3)
        self.gv = self._pad([c["g"]["v"][:, 0] for c in self.clips])           # root velocities (K, Tmax, 3)
        self.gw = self._pad([c["g"]["w"][:, 0] for c in self.clips])

    def _upload_starts(self):
        """IK qpos (MuJoCo: pos, quat wxyz, joints) -> root pose (xyzw), world root velocity, joint pos/vel."""
        root, vel, qj, qdj = [], [], [], []
        for c in self.clips:
            Q = c["Q"]
            Qd = np.zeros((len(Q), self.mj_model.nv))
            for t in range(len(Q) - 1):
                mujoco.mj_differentiatePos(self.mj_model, Qd[t], 1.0 / c["fps"], Q[t], Q[t + 1])
            Qd[-1] = Qd[-2]
            Rb = np.zeros((len(Q), 9))
            for t in range(len(Q)):
                mujoco.mju_quat2Mat(Rb[t], Q[t, 3:7])
            w_world = np.einsum("tij,tj->ti", Rb.reshape(-1, 3, 3), Qd[:, 3:6])  # MuJoCo free-joint w is local
            root.append(np.concatenate([Q[:, :3], Q[:, 4:7], Q[:, 3:4]], 1))     # wxyz -> xyzw
            vel.append(np.concatenate([Qd[:, :3], w_world], 1))
            qj.append(Q[:, 7:]); qdj.append(Qd[:, 6:])
        self.s_root, self.s_vel, self.s_q, self.s_qd = map(self._pad, (root, vel, qj, qdj))

    def _psi(self):
        if not self.paper:
            return torch.ones(self.num_envs, device=self.device)
        return (self.episode_length_buf.float() / self.n_psi).clamp(max=1.0)

    def _frame(self, steps):
        steps = (steps - self.n_psi).clamp(min=0)            # paper init: the reference is paused while psi < 1
        f = torch.round(self.t0 + steps * DT * self.fps[self.clip_id]).long()
        return torch.minimum(f, self.T[self.clip_id] - 1)

    # --- S3 hooks (same interface as the MuJoCo env) -----------------------------------------------------------
    def set_params(self, p):
        self.p = p
        for c in self.clips:
            c["z_nom"] = ref.vertical(c["m"], c["c"], FEET, c["h_feet"], p, c.get("foot_off"))   # ADR 0011: lowest foot on the floor
            c["g"] = ref.reference(c["m"], c["c"], p, c["z_nom"])
        self._upload_reference()

    def refresh_ik(self):
        if self.paper:                           # learned init needs no IK start poses
            return
        for c in self.clips:
            c["Q"], _, _ = ik.solve(self.mj_model, self.mj_data, c["g"])
        self._upload_starts()

    def take_batch(self):
        D, self.D = self.D, []
        if not D:
            return (np.zeros(0),) * 6
        k, f, x, R = (torch.cat(v).cpu().numpy() for v in zip(*D))
        if len(k) > self.cfg.max_batch:          # ponytail: random subsample; the gradient is a mean, so unbiased
            sel = self.batch_rng.choice(len(k), self.cfg.max_batch, replace=False)
            k, f, x, R = k[sel], f[sel], x[sel], R[sel]
        xm, Rm, zn = np.zeros(x.shape), np.zeros(R.shape), np.zeros(len(k))
        for j, c in enumerate(self.clips):
            s = k == j
            xm[s], Rm[s], zn[s] = c["m"]["x"][f[s]][:, c["c"]["src"]], c["m"]["R"][f[s]][:, c["c"]["src"]], c["z_nom"]
        return xm, Rm, zn, x.astype(np.float64), R.astype(np.float64), k

    # --- DirectRLEnv hooks -------------------------------------------------------------------------------------
    def _pre_physics_step(self, actions):
        actions = torch.clamp(actions, -self.act_lim, self.act_lim)   # ADR 0011: bounded wrench and a_{t-1}, a_{t-2}
        self.actions = actions.clone()
        q_tgt = (self.q_stand + JOINT_SCALE * actions[:, :NJ]).clamp(self.ctrl_lo, self.ctrl_hi)
        self.robot.actuators.target_command.set_position_index(value=q_tgt[:, self.il2mj])
        self.wrench = deadband(actions[:, NJ:]) * torch.tensor([F_SCALE] * 3 + [T_SCALE] * 3, device=self.device)
        pelvis = self.bodies[:1]                 # world-frame force + torque at the pelvis CoM (MuJoCo xfrc_applied)
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self.wrench[:, None, :3], torques=self.wrench[:, None, 3:], body_ids=pelvis, is_global=True)

    def _apply_action(self):
        pass                                      # targets and wrench are buffered; write_data_to_sim applies them

    def _sim_state(self):
        d = self.robot.data
        x = d.body_link_pos_w.torch[:, self.bodies] - self.scene.env_origins[:, None]
        R = quat_xyzw_to_mat(d.body_link_quat_w.torch[:, self.bodies])
        return x, R

    def _get_dones(self):
        d = self.robot.data
        self.sx, self.sR = self._sim_state()
        f = self._frame(self.episode_length_buf)
        k = self.clip_id
        go = (self._psi() >= 1).float()[:, None]     # ADR 0012: reference paused (psi < 1) -> root velocity target 0
        self.g_now = dict(x=self.gx[k, f], R=self.gR[k, f], v=self.gv[k, f] * go, w=self.gw[k, f] * go)
        self.err_pos = (self.g_now["x"] - self.sx).norm(dim=-1)
        torso_ori = rw.geodesic_sq(self.sR[:, TORSO], self.g_now["R"][:, TORSO]).sqrt()
        off_track = (self.err_pos[:, TORSO] > TERM_POS) | (torso_ori > TERM_ORI)
        # ADR 0011: a non-finite or runaway state (MJWarp blow-up) fails at once, at any psi, and is reset before
        # _get_observations, so it never reaches the policy's observation normalizer
        qd, v, w = d.joint_vel.torch, d.root_link_lin_vel_w.torch, d.root_link_ang_vel_w.torch
        finite = (torch.isfinite(self.sx).all(-1).all(-1) & torch.isfinite(qd).all(-1) & torch.isfinite(v).all(-1)
                  & torch.isfinite(w).all(-1))
        self.bad = ~finite | (qd.abs().amax(-1) > RUNAWAY[0]) | (v.norm(dim=-1) > RUNAWAY[1]) | \
                   (w.norm(dim=-1) > RUNAWAY[2])
        failed = (off_track & (self._psi() >= 1)) | self.bad
        if self.no_term:
            self.would_fail |= failed
            failed = torch.zeros_like(failed)
        ended = (self._frame(self.episode_length_buf + 1) >= self.T[k] - 1) | \
                (self.episode_length_buf >= self.max_episode_length)
        self.qvel = d.joint_vel.torch[:, self.mj2il]
        return failed, ended & ~failed

    def _get_rewards(self):
        d, a = self.robot.data, self.actions
        s = dict(x=self.sx, R=self.sR, v=d.root_link_lin_vel_w.torch, w=d.root_link_ang_vel_w.torch)
        psi = self._psi()
        terms = rw.tracking(s, self.g_now, psi)
        tau = d.applied_torque.torch[:, self.mj2il]
        qdd = (self.qvel - self.qvel_prev) / DT
        terms |= rw.regularization(tau, qdd, a[:, :NJ], self.a1[:, :NJ], self.a2[:, :NJ],
                                   self.wrench[:, :3], self.wrench[:, 3:], psi)
        rew = sum(terms.values()).clamp(min=0) * DT    # same clip at 0 as the Mac env (ponytail note there)
        failed = self.reset_terminated
        rew[failed] = 0.0
        if self.record:
            ok = ~failed & (psi >= 1)                # paper: segments with psi < 1 are excluded from D
            self.D.append((self.clip_id[ok], self._frame(self.episode_length_buf)[ok], self.sx[ok], self.sR[ok]))
        ok = ~self.bad                               # ADR 0011: blown-up envs are counted, not averaged in
        self.extras["log"] = {f"/reward/{k}": v[ok].mean() for k, v in terms.items() if k != "survival"} | {
            "/track/body_err_cm": self.err_pos[ok].mean() * 100,
            "/track/wrench_frac": self.wrench[ok, :3].abs().sum(1).mean() / (MASS * 9.81),
            "/track/fail_rate": failed.float().mean(),
            "/track/blowups": self.bad.float().sum()}
        self.a2, self.a1, self.qvel_prev = self.a1, a.clone(), self.qvel
        done = failed | self.reset_time_outs
        self.episodes.index_add_(0, self.clip_id[done], torch.ones_like(self.clip_id[done], dtype=torch.float32))
        self.fails.index_add_(0, self.clip_id[failed], torch.ones_like(self.clip_id[failed], dtype=torch.float32))
        return rew

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device).long()
        super()._reset_idx(env_ids)
        n = len(env_ids)
        p = (self.fails + 1) / (self.episodes + 2)          # adaptive sampling: clips that fail more are drawn more
        k = torch.multinomial(p / p.sum(), n, replacement=True)
        if self.fixed_start is not None:
            f = torch.full((n,), self.fixed_start, device=self.device, dtype=torch.long)
        else:
            i = (torch.rand(n, device=self.device) * self.n_pool[k]).long()   # uniform over the allowed start frames
            f = self.pool[k, i]
        if self.paper:
            # paper Sec. 6: root state = source root (the reference root pair g at frame f), joints ~ N(nominal, sigma^2).
            # ponytail: pelvis lifted to at least the T-pose standing height so straight legs start above the floor;
            # velocities 0 because the reference is paused while psi < 1 (the paper does not say).
            root = torch.cat([self.gx[k, f, 0], mat_to_quat_xyzw(self.gR[k, f, 0])], -1)
            root[:, 2] = root[:, 2].clamp(min=ROOT_HEIGHT + 0.01)
            vel = torch.zeros(n, 6, device=self.device)
            q = (self.q_nom + self.cfg.init_sigma * torch.randn(n, NJ, device=self.device)).clamp(self.init_lo,
                                                                                                   self.init_hi)
            qd = torch.zeros_like(q)
        else:
            root, vel, q, qd = self.s_root[k, f].clone(), self.s_vel[k, f], self.s_q[k, f], self.s_qd[k, f]
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_link_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.robot.write_joint_state_to_sim_index(
            position=q[:, self.il2mj], velocity=qd[:, self.il2mj], env_ids=env_ids)
        a = torch.zeros(n, NJ + 6, device=self.device)
        a[:, :NJ] = ((q - self.q_stand) / JOINT_SCALE).clamp(-3, 3)
        self.clip_id[env_ids], self.t0[env_ids] = k, f.float()
        self.a1[env_ids], self.a2[env_ids], self.actions[env_ids] = a, a, a
        self.qvel_prev[env_ids] = qd

    def _get_observations(self):
        d = self.robot.data
        x0 = d.root_link_pos_w.torch - self.scene.env_origins
        R = quat_xyzw_to_mat(d.root_link_quat_w.torch)                   # (N,3,3) pelvis
        Rh = R @ self.R0T                                                 # identity for the G1 (ROOT_QUAT = 1)
        yaw = torch.atan2(Rh[:, 1, 0], Rh[:, 0, 0])
        cy, sy, z, o = torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw), torch.ones_like(yaw)
        Hz = torch.stack([cy, -sy, z, sy, cy, z, z, z, o], -1).reshape(-1, 3, 3)
        Rt = R.transpose(1, 2)
        tgt = []
        for s in LOOKAHEAD:
            f = self._frame(self.episode_length_buf + s)
            gx, gR = self.gx[self.clip_id, f], self.gR[self.clip_id, f]
            tgt += [torch.einsum("nbi,nij->nbj", gx - x0[:, None], Hz).flatten(1),
                    (Hz.transpose(1, 2)[:, None] @ gR)[..., :2].flatten(1)]
        obs = torch.cat([
            x0[:, 2:3], -Rt[:, :, 2], (Rt @ d.root_link_lin_vel_w.torch[..., None])[..., 0],
            d.root_link_ang_vel_b.torch, d.joint_pos.torch[:, self.mj2il] - self.q_stand,
            d.joint_vel.torch[:, self.mj2il], self.a1, self.a2, self._psi()[:, None], *tgt], -1)
        obs = torch.nan_to_num(obs, nan=0.0, posinf=OBS_CLIP, neginf=-OBS_CLIP).clamp(-OBS_CLIP, OBS_CLIP)  # ADR 0011
        return {"policy": obs}


def make_env(cfg, clips, num_envs):
    """Call inside isaaclab.app.launch_simulation(cfg, ...): build the env and its rsl_rl wrapper. -> (env, wrapped)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    cfg.clips = [str(c) for c in clips]
    cfg.scene.num_envs = num_envs
    if cfg.init == "paper":
        cfg.episode_length_s = 10.0 + cfg.psi_time  # 10 s of tracking after the psi ramp, as with RSI
    env = G1TrackingEnv(cfg)
    return env, RslRlVecEnvWrapper(env)
