"""ReActor toy T0 (paper Sec. 1 + Table 3): measure the retargeting artifacts of the current human -> biped pipeline.

Three versions of the same CMU 07_01 walk on the 12-DoF XM430 biped:
  A  kinematic : the IK reference itself (set qpos every frame, no physics)  -> what retarget_walk.py made
  B  open-loop : physics, servos get the IK joint angles, nobody balances    -> is the reference physically feasible?
  C  track_v1  : physics, the RL tracking policy follows the reference       -> what RL tracking fixes, what stays

Metrics (paper Table 3, contact state taken from the reference, like the paper):
  ground penetration : share of frames with any robot-floor penetration > 1 cm, mean depth over those frames
  self-penetration   : share of frames where the left and right legs intersect, mean depth (same chain ignored)
  foot sliding       : mean horizontal sole speed while the reference says that foot is on the ground
  foot floating      : mean sole-to-floor gap while the reference says that foot is on the ground

Lives in the ReActor workspace (toys/), but the robot, IK reference and policy come from the robot_sim repo:
set ROBOT_SIM if it is not at the default path. Needs mujoco, torch, stable-baselines3 (the workspace .venv has them).

Usage:  .venv/bin/python toys/t0_artifacts.py [--policy <robot_sim>/sim/runs.nosync/track_v1] [--seconds 10]
"""
import argparse
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROBOT_SIM = Path(os.environ.get("ROBOT_SIM", Path.home() / "Documents/private_ws/bipedal/robot_sim"))
SIM = ROBOT_SIM / "sim"
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "retarget"))
REF = SIM / "retarget" / "07_01_poses_robot.npz"
PEN_THRESHOLD = 0.01  # m, as in the paper


# ---------------------------------------------------------------------------------------------------------------
# Frame sampler: everything the metrics need from one robot configuration
# ---------------------------------------------------------------------------------------------------------------
class Probe:
    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.floor = model.geom("floor").id
        self.soles = [model.geom(f"{s}_sole").id for s in "lr"]
        # which leg each geom belongs to: 'l', 'r' or '' (base / floor)
        names = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
        self.leg = np.array([n[0] if n[:2] in ("l_", "r_") else "" for n in names])

    def frame(self, qpos):
        """-> dict(ground_pen, self_pen, sole_xy (2,2), sole_gap (2,)) for one configuration."""
        m, d = self.m, self.d
        d.qpos[:] = qpos
        mujoco.mj_forward(m, d)  # also runs collision detection, so d.contact holds penetrations (dist < 0)
        ground, self_pen = 0.0, 0.0
        for c in d.contact[: d.ncon]:
            depth = -c.dist
            if depth <= 0:
                continue
            g1, g2 = c.geom1, c.geom2
            if self.floor in (g1, g2):
                ground = max(ground, depth)
            elif {self.leg[g1], self.leg[g2]} == {"l", "r"}:  # left leg vs right leg = different chains
                self_pen = max(self_pen, depth)
        xy, gap = np.zeros((2, 2)), np.zeros(2)
        for i, g in enumerate(self.soles):
            bottom = d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
            xy[i], gap[i] = d.geom_xpos[g][:2], max(bottom, 0.0)
        return dict(ground_pen=ground, self_pen=self_pen, sole_xy=xy, sole_gap=gap)


# ---------------------------------------------------------------------------------------------------------------
# Table 3 metrics from a sequence of frames
# ---------------------------------------------------------------------------------------------------------------
def table3(frames, contact, dt):
    """frames: list of Probe.frame dicts, contact: (T, 2) bool reference contact, dt: frame spacing [s]."""
    g = np.array([f["ground_pen"] for f in frames])
    s = np.array([f["self_pen"] for f in frames])
    xy = np.array([f["sole_xy"] for f in frames])            # (T, 2 feet, 2)
    gap = np.array([f["sole_gap"] for f in frames])          # (T, 2)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=2) / dt  # (T-1, 2)
    on = contact[1:] & contact[:-1]                           # foot on the ground in both frames
    pen = g > PEN_THRESHOLD
    sp = s > 0.002  # 2 mm, below that it is mesh-hull noise
    return {
        "ground_pen_%": 100 * pen.mean(),
        "ground_pen_mm": 1000 * g[pen].mean() if pen.any() else 0.0,
        "self_pen_%": 100 * sp.mean(),
        "self_pen_mm": 1000 * s[sp].mean() if sp.any() else 0.0,
        "sliding_mm_s": 1000 * speed[on].mean(),
        "floating_mm": 1000 * gap[contact].mean(),
    }


# ---------------------------------------------------------------------------------------------------------------
# The three motions
# ---------------------------------------------------------------------------------------------------------------
def load_model(dt=0.002):
    from rl_walk_env import make_model
    return make_model(dt)


def run_kinematic(model, ref):
    probe = Probe(model)
    frames = [probe.frame(q) for q in ref["qpos"]]
    contact = np.stack([ref["l_contact"], ref["r_contact"]], 1)
    return table3(frames, contact, float(ref["dt"])), None


def run_open_loop(model, ref):
    from replay_walk import reference_velocity
    qpos, dt = ref["qpos"], float(ref["dt"])
    probe = Probe(model)
    d = mujoco.MjData(model)
    d.qpos[:], d.qvel[:] = qpos[0], reference_velocity(model, qpos, dt)[0]
    mujoco.mj_forward(model, d)
    nsub = round(dt / model.opt.timestep)
    frames, fell = [], None
    for k in range(len(qpos)):
        d.ctrl[:] = qpos[k, 7:]
        for _ in range(nsub):
            mujoco.mj_step(model, d)
        tilt = 2 * np.arccos(min(1.0, abs(np.dot(d.qpos[3:7], qpos[k, 3:7]))))
        if tilt > np.radians(45) or d.qpos[2] < 0.6 * qpos[k, 2]:
            fell = k * dt
            break  # after a fall the metrics measure lying on the floor, not the gait
        frames.append(probe.frame(d.qpos.copy()))
    contact = np.stack([ref["l_contact"], ref["r_contact"]], 1)[: len(frames)]
    return table3(frames, contact, dt), fell


def reference_contact_by_phase(ref, n):
    """Left contact over one gait cycle (same cycle rl_track_env loops), right = left shifted by half a cycle."""
    lc = ref["l_contact"].astype(int)
    down = np.flatnonzero(np.diff(lc) == 1) + 1
    a, b = down[0], down[1]
    t = a + np.arange(n) * (b - a) / n
    left = np.interp(t, np.arange(len(lc)), lc) > 0.5
    return left, np.roll(left, -n // 2)


def run_policy(run_dir, ref, seconds):
    import rl_track_env as T
    from play_track import load
    act = load(run_dir)
    env = T.TrackVecEnv(n_envs=1, randomize=False, nthread=1)
    probe = Probe(env.nominal)
    obs = env.reset()
    env.phase[:] = 0
    env._reset(np.array([0]))
    env.phase[:] = 0
    obs = env._obs()
    n = env.ref["n"]
    left, right = reference_contact_by_phase(ref, n)
    frames, contact, fell = [], [], None
    dphase = T.POLICY_DT / env.ref["period"]
    for step in range(int(seconds / T.POLICY_DT)):
        ph0 = env.phase[0]
        obs, _, done, _ = env.step(act(obs))
        if done[0]:
            fell = step * T.POLICY_DT
            break
        for j in range(env.nstep):  # every physics sub-step (4 ms)
            ph = (ph0 + dphase * (j + 1) / env.nstep) % 1
            k = int(round(ph * n)) % n
            frames.append(probe.frame(env.state_out[0, j, 1:20]))
            contact.append([left[k], right[k]])
    return table3(frames, np.array(contact), env.sim_dt), fell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(SIM / "runs.nosync" / "track_v1"))
    ap.add_argument("--seconds", type=float, default=10)
    args = ap.parse_args()
    ref = dict(np.load(REF))
    model = load_model()
    rows = {"A kinematic (IK)": run_kinematic(model, ref),
            "B open-loop physics": run_open_loop(model, ref)}
    if Path(args.policy, "model.zip").exists():
        rows["C track_v1 (RL)"] = run_policy(args.policy, ref, args.seconds)
    keys = list(next(iter(rows.values()))[0])
    print(f"{'':22s}" + "".join(f"{k:>15s}" for k in keys) + f"{'fell at [s]':>13s}")
    for name, (r, fell) in rows.items():
        print(f"{name:22s}" + "".join(f"{r[k]:15.1f}" for k in keys) + f"{'-' if fell is None else f'{fell:.2f}':>13s}")


if __name__ == "__main__":
    main()
