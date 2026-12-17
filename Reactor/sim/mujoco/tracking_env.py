"""S2: G1 motion-tracking env for rsl_rl (paper Sec. 6, ADR 0007). N MjData stepped in one process.

Action (35): 29 absolute joint PD setpoints (q_stand + 0.5 a) + root wrench (f, tau) with deadband d = 0.1 (eq. 19).
Observation: eq. 20 (root height, projected gravity, root lin/ang vel, q, qdot, a_{t-1}, a_{t-2}, psi) + targets
g_{t+1}, g_{t+10} (14 body frames: position + 6D rotation, in the robot's heading frame).
Reward: core/reward.py (Tab. 1). Start: RSI from the S1b IK poses (ADR 0007 deviation), psi = 1.
ADR 0011 (shared with the Isaac Lab env): actions clipped, observations cleaned and clipped, non-finite or runaway
velocities end the episode as a failure.
"""
import mujoco
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv

from Reactor.core import reference as ref
from Reactor.core import reward as rw
from Reactor.core.motion import WS
from Reactor.robots.active import FEET, MASS, PAIRS
from Reactor.robots.active import TORSO  # noqa: F401  PAIRS index of the trunk pair (G1: torso_link = 1)
from Reactor.sim.mujoco import ik
from Reactor.sim.mujoco.g1 import body_ids, build_reference, load
from Reactor.sim.mujoco.show_reference import clip_name

DT, JOINT_SCALE, DEADBAND = 0.02, 0.5, 0.1
F_SCALE, T_SCALE = 0.5 * MASS * 9.81, 50.0      # wrench action 1 -> half body weight / 50 Nm
TERM_POS, TERM_ORI = 0.5, 1.0                   # torso error that ends an episode [m, rad]
LOOKAHEAD = (1, 10)                             # target frames given to the policy, in control steps
ACT_CLIP = 10.0, 6.0                            # ADR 0011: |joint action|, |wrench action| (bounds above every value seen)
OBS_CLIP = 100.0                                # ADR 0011: |observation entry| (NaN -> 0 first)
RUNAWAY = 100.0, 20.0, 50.0                     # ADR 0011: fail above |qd| [rad/s], |root v| [m/s], |root w| [rad/s]


def deadband(a, d=DEADBAND):
    return np.sign(a) * np.maximum(0.0, np.abs(a) - d)


def runaway(qpos, qvel):
    """ADR 0011: True if the free-joint state is non-finite or moves faster than any real G1 motion (blow-up)."""
    if not (np.isfinite(qpos).all() and np.isfinite(qvel).all()):
        return True
    return bool(np.abs(qvel[6:]).max() > RUNAWAY[0] or np.linalg.norm(qvel[:3]) > RUNAWAY[1]
                or np.linalg.norm(qvel[3:6]) > RUNAWAY[2])


class G1TrackingEnv(VecEnv):
    def __init__(self, clips, num_envs=32, device="cpu", seed=0):
        self.model, _ = load()
        self.datas = [mujoco.MjData(self.model) for _ in range(num_envs)]
        self.num_envs, self.device, self.cfg = num_envs, device, dict(clips=[str(c) for c in clips])
        self.rng = np.random.default_rng(seed)
        self.nsub = round(DT / self.model.opt.timestep)
        self.bodies, self.pelvis = body_ids(self.model), self.model.body(PAIRS[0][1]).id
        self.q_stand = self.model.key("stand").qpos[7:].copy()
        self.ctrl_lo, self.ctrl_hi = self.model.actuator_ctrlrange.T
        self.nj = self.model.nu
        self.num_actions = self.nj + 6
        self.max_episode_length = int(10.0 / DT)
        self.fixed_start = None                  # eval: start every episode at this frame instead of a random one

        self.clips = []                          # per clip: reference g, IK poses/velocities, fps
        for clip in clips:
            m, cal, g, z_nom, xt = build_reference(clip, self.model, self.datas[0])
            ik = WS / f"Reactor/outputs/s1b_ik/{clip_name(clip)}/ik.npz"
            if not ik.exists():
                raise FileNotFoundError(f"{ik} missing: run `-m Reactor.sim.mujoco.kinematic_baseline {clip}` first")
            Q = np.load(ik)["qpos"]
            Qd = np.zeros((len(Q), self.model.nv))
            for t in range(len(Q) - 1):
                mujoco.mj_differentiatePos(self.model, Qd[t], 1.0 / m["fps"], Q[t], Q[t + 1])
            Qd[-1] = Qd[-2]
            self.clips.append(dict(g=g, Q=Q, Qd=Qd, fps=m["fps"], T=len(Q), name=clip_name(clip), m=m, c=cal, z_nom=z_nom,
                                   h_feet=xt[FEET, 2]))
        self.p = ref.zero_params(len(PAIRS))
        self.record = False                      # S3: collect (clip, frame, sim frames) pairs D for the upper level
        self.D = []
        self.fails, self.episodes = np.zeros(len(self.clips)), np.zeros(len(self.clips))

        N = num_envs
        self.clip_id, self.t0 = np.zeros(N, int), np.zeros(N)
        self.episode_length_buf = torch.zeros(N, dtype=torch.long)
        self.a1, self.a2 = np.zeros((N, self.num_actions)), np.zeros((N, self.num_actions))
        self.qvel_prev = np.zeros((N, self.nj))
        self.reset_idx(np.arange(N))
        self.obs = self._observe()

    # --- reference -------------------------------------------------------------------------------------------
    def _frame(self, i, steps):
        c = self.clips[self.clip_id[i]]
        return min(int(round(self.t0[i] + steps * DT * c["fps"])), c["T"] - 1)

    def _target(self, i, f):
        g = self.clips[self.clip_id[i]]["g"]
        return {k: g[k][f] for k in ("x", "R", "v", "w")}

    # --- upper level (S3) ------------------------------------------------------------------------------------
    def set_params(self, p):
        """New retargeting parameters p -> rebuild z_nom(p) (ADR 0011) and the reference g of every clip (eqs. 10-13)."""
        self.p = p
        for c in self.clips:
            c["z_nom"] = ref.vertical(c["m"], c["c"], FEET, c["h_feet"], p)
            c["g"] = ref.reference(c["m"], c["c"], p, c["z_nom"])

    def refresh_ik(self):
        """Re-solve the RSI start poses for the current reference (they drift from g(p) as p moves)."""
        for c in self.clips:
            Q, _, _ = ik.solve(self.model, self.datas[0], c["g"])
            Qd = np.zeros((len(Q), self.model.nv))
            for t in range(len(Q) - 1):
                mujoco.mj_differentiatePos(self.model, Qd[t], 1.0 / c["fps"], Q[t], Q[t + 1])
            Qd[-1] = Qd[-2]
            c["Q"], c["Qd"] = Q, Qd

    def take_batch(self):
        """D collected since the last call, as arrays: source frames of the pairs, z_nom, sim frames, clip index."""
        D, self.D = self.D, []
        xm, Rm, zn, xs, Rs, ks = [], [], [], [], [], []
        for k, f, x, R in D:
            c = self.clips[k]
            xm.append(c["m"]["x"][f, c["c"]["src"]]); Rm.append(c["m"]["R"][f, c["c"]["src"]])
            zn.append(c["z_nom"]); xs.append(x); Rs.append(R); ks.append(k)
        return np.array(xm), np.array(Rm), np.array(zn), np.array(xs), np.array(Rs), np.array(ks)

    # --- reset -----------------------------------------------------------------------------------------------
    def reset_idx(self, ids):
        p = (self.fails + 1) / (self.episodes + 2)      # adaptive sampling: clips that fail more are drawn more
        for i in ids:
            k = self.rng.choice(len(self.clips), p=p / p.sum())
            c = self.clips[k]
            f = self.fixed_start if self.fixed_start is not None else self.rng.integers(0, max(1, c["T"] - int(0.5 * c["fps"])))
            d = self.datas[i]
            mujoco.mj_resetData(self.model, d)
            d.qpos[:], d.qvel[:] = c["Q"][f], c["Qd"][f]
            mujoco.mj_forward(self.model, d)
            a = np.zeros(self.num_actions)
            a[:self.nj] = np.clip((c["Q"][f, 7:] - self.q_stand) / JOINT_SCALE, -3, 3)
            self.clip_id[i], self.t0[i] = k, f
            self.a1[i], self.a2[i], self.qvel_prev[i] = a, a, d.qvel[6:]
        self.episode_length_buf[ids] = 0

    # --- observation -----------------------------------------------------------------------------------------
    def _observe(self):
        obs = []
        for i, d in enumerate(self.datas):
            R = d.xmat[self.pelvis].reshape(3, 3)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            cy, sy = np.cos(yaw), np.sin(yaw)
            Hz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            tgt = []
            for s in LOOKAHEAD:
                g = self._target(i, self._frame(i, self.episode_length_buf[i].item() + s))
                tgt += [((g["x"] - d.xpos[self.pelvis]) @ Hz).ravel(), (Hz.T @ g["R"])[..., :2].ravel()]
            obs.append(np.concatenate([
                [d.qpos[2]], R.T @ [0, 0, -1.0], R.T @ d.qvel[:3], d.qvel[3:6],
                d.qpos[7:] - self.q_stand, d.qvel[6:], self.a1[i], self.a2[i], [1.0], *tgt]))
        obs = np.clip(np.nan_to_num(np.array(obs), nan=0.0, posinf=OBS_CLIP, neginf=-OBS_CLIP), -OBS_CLIP, OBS_CLIP)
        return TensorDict({"policy": torch.as_tensor(obs, dtype=torch.float32)}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.obs

    # --- step ------------------------------------------------------------------------------------------------
    def step(self, actions):
        lim = np.repeat(ACT_CLIP, [self.nj, 6])
        a = np.clip(actions.detach().cpu().numpy().astype(np.float64), -lim, lim)   # ADR 0011
        N, B = self.num_envs, len(self.bodies)
        wrench = deadband(a[:, self.nj:]) * np.repeat([F_SCALE, T_SCALE], 3)   # world-frame force, torque
        sx, sR = np.zeros((N, B, 3)), np.zeros((N, B, 3, 3))
        sv, sw, tau, qdd = np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, self.nj)), np.zeros((N, self.nj))
        bad = np.zeros(N, bool)
        gx, gR, gv, gw = np.zeros((N, B, 3)), np.zeros((N, B, 3, 3)), np.zeros((N, 3)), np.zeros((N, 3))
        self.episode_length_buf += 1
        for i, d in enumerate(self.datas):
            d.ctrl[:] = np.clip(self.q_stand + JOINT_SCALE * a[i, :self.nj], self.ctrl_lo, self.ctrl_hi)
            d.xfrc_applied[self.pelvis] = wrench[i]
            for _ in range(self.nsub):
                mujoco.mj_step(self.model, d)
            bad[i] = runaway(d.qpos, d.qvel)
            sx[i], sR[i] = d.xpos[self.bodies], d.xmat[self.bodies].reshape(-1, 3, 3)
            sv[i], sw[i] = d.qvel[:3], sR[i, 0] @ d.qvel[3:6]
            tau[i], qdd[i] = d.actuator_force, (d.qvel[6:] - self.qvel_prev[i]) / DT
            self.qvel_prev[i] = d.qvel[6:]
            g = self._target(i, self._frame(i, self.episode_length_buf[i].item()))
            gx[i], gR[i], gv[i], gw[i] = g["x"], g["R"], g["v"][0], g["w"][0]

        T_ = lambda x: torch.as_tensor(x, dtype=torch.float32)
        terms = rw.tracking(dict(x=T_(sx), R=T_(sR), v=T_(sv), w=T_(sw)), dict(x=T_(gx), R=T_(gR), v=T_(gv), w=T_(gw)))
        terms |= rw.regularization(T_(tau), T_(qdd), T_(a[:, :self.nj]), T_(self.a1[:, :self.nj]),
                                   T_(self.a2[:, :self.nj]), T_(wrench[:, :3]), T_(wrench[:, 3:]))
        # ponytail: clip at 0 (legged_gym only_positive_rewards). With a negative step reward, falling early pays more
        # than living (run walk_0701: episodes shrank to 4 steps). Remove if tracking gets good enough to stay > 0.
        rew = sum(terms.values()).clamp(min=0) * DT

        err_pos = np.linalg.norm(gx - sx, axis=-1)
        torso_ori = np.sqrt(rw.geodesic_sq(T_(sR[:, TORSO]), T_(gR[:, TORSO])).numpy())
        failed = (err_pos[:, TORSO] > TERM_POS) | (torso_ori > TERM_ORI) | ~np.isfinite(sx).all((1, 2)) | bad
        ended = np.array([self._frame(i, self.episode_length_buf[i].item() + 1) >= self.clips[self.clip_id[i]]["T"] - 1
                          for i in range(N)]) | (self.episode_length_buf.numpy() >= self.max_episode_length)
        time_outs = ended & ~failed
        done = failed | ended
        rew[torch.as_tensor(failed)] = 0.0       # no survival bonus on the step that falls
        if self.record:                          # eq. 7 data: pairs (s_t, g_t) of robots still tracking
            for i in np.flatnonzero(~failed):
                self.D.append((self.clip_id[i], self._frame(i, self.episode_length_buf[i].item()), sx[i], sR[i]))

        ok = ~bad                                # ADR 0011: blown-up envs are counted, not averaged in
        log = {f"/reward/{k}": v[torch.as_tensor(ok)].mean() for k, v in terms.items() if k != "survival"}
        log |= {"/track/body_err_cm": err_pos[ok].mean() * 100,
                "/track/wrench_frac": np.abs(wrench[ok, :3]).sum(1).mean() / (MASS * 9.81),
                "/track/fail_rate": failed.mean(), "/track/blowups": float(bad.sum())}
        self.a2, self.a1 = self.a1, a.copy()
        ids = np.flatnonzero(done)
        if len(ids):
            np.add.at(self.episodes, self.clip_id[ids], 1)
            np.add.at(self.fails, self.clip_id[failed], 1)
            self.reset_idx(ids)
        self.obs = self._observe()
        return self.obs, rew, torch.as_tensor(done), dict(time_outs=torch.as_tensor(time_outs), log=log)


if __name__ == "__main__":  # smoke test: zero joint offsets + no wrench from IK starts, rewards finite, resets work
    import time
    env = G1TrackingEnv([WS / "dataset/CMU/07/07_01_poses.npz"], num_envs=8)
    obs = env.get_observations()["policy"]
    print("obs dim", obs.shape[1], "actions", env.num_actions)
    t = time.time()
    for _ in range(50):
        o, r, d, x = env.step(torch.zeros(env.num_envs, env.num_actions))
        assert torch.isfinite(o["policy"]).all() and torch.isfinite(r).all()
    print(f"{(time.time() - t) / 50 / env.num_envs * 1e3:.2f} ms per env step; last reward {r.mean():.3f}; "
          f"body err {x['log']['/track/body_err_cm']:.1f} cm; episodes {env.episodes}, fails {env.fails}")
