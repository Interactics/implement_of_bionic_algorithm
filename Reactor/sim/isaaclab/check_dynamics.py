"""Is the Isaac Lab (Newton/MJWarp) G1 the same *dynamic* system as the MuJoCo G1 the code was first written for?

  python -m Reactor.sim.isaaclab.check_dynamics            # ~1 min, 2 envs; fine next to running trainings

check_port.py compares the env's math on identical states (no simulator), check_asset.py names, mass, FK and standing.
This one sends the same actions through `env.step` and through MuJoCo (same formulas as sim/mujoco/tracking_env.py)
from the same start state and compares the motion:
  A  hover: helper force = body weight, in the air      -> force scale, direction, gravity, mass
  B  push:  + 0.25 weight along world x                 -> force frame (world), no drift in y/z
  C  twist: + 50 Nm about world z                       -> torque scale, frame, application at the pelvis
  D  joints: step in arm/leg setpoints while hovering   -> joint order, PD gains, armature, friction loss, effort limits
  E  stand: q_stand on the floor, 2 s                   -> contact, foot geometry
  F  slide: standing, pushed with 0.3-0.8 weight along x -> floor friction (does the robot slide the same way?)
plus the first observation after a reset (no stale state) and the joint torques that enter the torque penalty.

Result 2026-12-14 (devlog 2026-12-14-adr0012-paper-alignment): A-C, E, F agree to < 1 %, model constants are identical.
D: identical while the PD torque is below its limit; when it saturates, Isaac's joints accelerate more slowly (up to
~2x on light joints, 16 deg apart for 1-3 control steps on a 57 deg wrist step). Cause: Newton clamps the summed
actuator torque per joint (`jnt_actfrcrange`), the MJCF per actuator (`forcerange`). With the implicitfast integrator
MuJoCo drops a clamped actuator's damping from the implicit matrix, but not under a joint-level clamp, so a saturated
joint keeps an extra h * kd of apparent inertia. MuJoCo with the clamp moved to the joint and a 2.5 ms step reproduces
Isaac's response to 2 decimals. It shrinks with the physics step (num_substeps).
and prints the per-joint model constants Isaac Lab reports next to the MJCF's.
"""
import argparse

import mujoco
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from Reactor.train import clip_path


def main():
    ap = argparse.ArgumentParser()
    add_launcher_args(ap)
    a = ap.parse_args()
    from Reactor.sim.isaaclab.assets import mujoco_joint_table
    from Reactor.sim.isaaclab.g1_tracking_env import NJ, G1TrackingEnvCfg, make_env
    from Reactor.sim.mujoco.tracking_env import DEADBAND, DT, F_SCALE, JOINT_SCALE, T_SCALE
    cfg = G1TrackingEnvCfg()
    cfg.init = "paper"
    with launch_simulation(cfg, a):
        env, venv = make_env(cfg, [clip_path("60_01")], 2)
        robot, m, dev = env.robot, env.mj_model, env.device
        names, kp, kd, eff, arm, q_stand = mujoco_joint_table()
        env.no_term, env.fixed_start = True, 0
        env.cfg.episode_length_s = 1e6
        obs, _ = venv.reset()
        z_obs, z_sim = obs["policy"][:, 0].cpu().numpy(), robot.data.root_link_pos_w.torch[:, 2].cpu().numpy()
        print(f"== first observation after reset: root height in obs {z_obs.round(4)}, in the simulator {z_sim.round(4)}, "
              f"psi {obs['policy'][:, 1 + 9 + 2 * NJ + 2 * (NJ + 6)].cpu().numpy()} ==")

        # --- model constants --------------------------------------------------------------------------------
        d = robot.data
        print("== model constants (Isaac Lab data vs MJCF), MuJoCo joint order ==")
        def show(label, attr, ref):
            v = getattr(d, attr, None)
            if v is None:
                print(f"  {label}: robot.data.{attr} not available")
                return
            v = v.torch[0, env.mj2il].cpu().numpy() if v.torch.dim() == 2 else v.torch[0].cpu().numpy()
            ref = np.asarray(ref)
            print(f"  {label}: max |Isaac - MJCF| = {np.abs(v - ref).max():.4g}  (Isaac {v.min():.4g}..{v.max():.4g}, "
                  f"MJCF {ref.min():.4g}..{ref.max():.4g})")
        show("stiffness kp", "joint_stiffness", [kp[n] for n in names])
        show("damping kd", "joint_damping", [kd[n] for n in names])
        show("armature", "joint_armature", [arm[n] for n in names])
        show("effort limit", "joint_effort_limits", [eff[n] for n in names])
        fl = [m.dof_frictionloss[m.jnt_dofadr[m.joint(n).id]] for n in names]
        show("friction loss", "joint_friction_coeff", fl)
        lim = getattr(d, "joint_pos_limits", None)
        if lim is not None:
            L = lim.torch[0, env.mj2il].cpu().numpy()
            R = np.array([m.jnt_range[m.joint(n).id] for n in names])
            print(f"  joint limits: max |Isaac - MJCF| = {np.abs(L - R).max():.4g}")
        print(f"  mass: Isaac {d.body_mass.torch[0].sum():.3f} kg, MuJoCo {m.body_subtreemass[1]:.3f} kg; "
              f"control dt {env.step_dt:.4f} s, physics dt {env.physics_dt:.4f} s (MuJoCo {m.opt.timestep:.4f} s)")
        try:
            from isaaclab_newton.physics.newton_manager import NewtonManager
            nm = NewtonManager.get_model()
            mu = nm.shape_material_mu.numpy()
            print(f"  Newton shapes: {nm.shape_count}, friction mu values {sorted(set(np.round(mu, 3).tolist()))}; "
                  f"MJCF foot spheres {m.geom_friction[m.geom('floor').id + 1:, 0].min():.2f}..., floor "
                  f"{m.geom_friction[m.geom('floor').id, 0]:.2f}; gravity {getattr(nm, 'gravity', None)}")
        except Exception as e:                                   # noqa: BLE001  (diagnostic only)
            print("  Newton model not readable:", repr(e)[:120])

        # --- same start state, same actions, both simulators -------------------------------------------------
        md = mujoco.MjData(m)
        pelvis = m.body("pelvis").id
        qs = np.array([q_stand[n] for n in names])
        lo, hi = m.actuator_ctrlrange.T
        nsub = round(DT / m.opt.timestep)

        def set_state(z):
            N = env.num_envs
            root = torch.zeros(N, 7, device=dev)
            root[:, 2], root[:, 6] = z, 1.0
            root[:, :3] += env.scene.env_origins
            robot.write_root_link_pose_to_sim_index(root_pose=root)
            robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
            q = env.q_stand.expand(N, NJ)[:, env.il2mj].contiguous()
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            mujoco.mj_resetData(m, md)
            md.qpos[:] = m.key("stand").qpos
            md.qpos[2] = z
            mujoco.mj_forward(m, md)

        def isaac_q():
            rq = d.root_link_quat_w.torch[0].cpu().numpy()
            return np.concatenate([(d.root_link_pos_w.torch[0] - env.scene.env_origins[0]).cpu().numpy(), rq[[3, 0, 1, 2]],
                                   d.joint_pos.torch[0, env.mj2il].cpu().numpy()])

        def run(z, act, steps):
            """act: (35,) action held for `steps` control steps. -> Isaac qpos (steps, 36), MuJoCo qpos (steps, 36)."""
            set_state(z)
            at = torch.as_tensor(act, dtype=torch.float32, device=dev).expand(env.num_envs, -1)
            w = np.sign(act[NJ:]) * np.maximum(0, np.abs(act[NJ:]) - DEADBAND) * np.repeat([F_SCALE, T_SCALE], 3)
            QI, QM = [], []
            for _ in range(steps):
                env.step(at)
                QI.append(isaac_q())
                md.ctrl[:] = np.clip(qs + JOINT_SCALE * act[:NJ], lo, hi)
                md.xfrc_applied[pelvis] = w
                for _ in range(nsub):
                    mujoco.mj_step(m, md)
                QM.append(md.qpos.copy())
            return np.array(QI), np.array(QM)

        def yaw(Q):
            w, x, y, z = Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6]
            return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

        hover = np.zeros(NJ + 6)
        hover[NJ + 2] = 2.0 + DEADBAND                       # (|a| - d) * F_SCALE = body weight
        print("== same actions in both simulators (Isaac | MuJoCo) ==")
        QI, QM = run(1.5, hover, 25)
        print(f"  A hover 0.5 s: pelvis dz {QI[-1, 2] - 1.5:+.4f} | {QM[-1, 2] - 1.5:+.4f} m  (0 = force equals weight)")
        act = hover.copy(); act[NJ] = 0.5 + DEADBAND
        QI, QM = run(1.5, act, 25)
        print(f"  B push x 0.25 weight, 0.5 s: dx {QI[-1, 0]:+.4f} | {QM[-1, 0]:+.4f} m (rigid body: {0.5 * 0.25 * 9.81 * 0.25:+.4f}), "
              f"dy {QI[-1, 1]:+.4f} | {QM[-1, 1]:+.4f}, dz {QI[-1, 2] - 1.5:+.4f} | {QM[-1, 2] - 1.5:+.4f}")
        act = hover.copy(); act[NJ + 5] = 1.0 + DEADBAND
        QI, QM = run(1.5, act, 25)
        print(f"  C twist 50 Nm about z, 0.5 s: yaw {np.degrees(yaw(QI)[-1]):+.2f} | {np.degrees(yaw(QM)[-1]):+.2f} deg, "
              f"pelvis xy drift {np.linalg.norm(QI[-1, :2]) * 100:.2f} | {np.linalg.norm(QM[-1, :2]) * 100:.2f} cm")
        act = hover.copy()
        for n, v in [("left_shoulder_pitch_joint", -2.0), ("right_shoulder_roll_joint", -1.5), ("left_elbow_joint", 1.5),
                     ("right_knee_joint", 1.5), ("left_hip_pitch_joint", -1.5), ("waist_yaw_joint", 1.0),
                     ("right_wrist_roll_joint", 2.0), ("left_ankle_pitch_joint", -1.0)]:
            act[names.index(n)] = v
        QI, QM = run(1.5, act, 50)
        dq = np.abs(QI[:, 7:] - QM[:, 7:])
        j = np.unravel_index(dq.argmax(), dq.shape)
        moved = np.abs(QM[-1, 7:] - qs).max()
        print(f"  D joint steps 1 s: max |q_Isaac - q_MuJoCo| over time and joints {np.degrees(dq.max()):.2f} deg "
              f"({names[j[1]]} at {j[0] * DT:.2f} s), at the end {np.degrees(dq[-1].max()):.2f} deg; joints moved up to "
              f"{np.degrees(moved):.0f} deg")
        for t in (2, 5, 10, 25):
            print(f"      t = {(t + 1) * DT:.2f} s: mean |dq| {np.degrees(dq[t].mean()):.2f} deg, max {np.degrees(dq[t].max()):.2f} deg")
        QI, QM = run(0.79, np.zeros(NJ + 6), 100)
        print(f"  E stand 2 s: pelvis z {QI[-1, 2]:.4f} | {QM[-1, 2]:.4f} m, xy drift {np.linalg.norm(QI[-1, :2]) * 100:.2f} | "
              f"{np.linalg.norm(QM[-1, :2]) * 100:.2f} cm")
        ti, tm = d.applied_torque.torch[0, env.mj2il].cpu().numpy(), md.actuator_force.copy()   # input of the torque reward
        j = np.abs(ti - tm).argmax()
        print(f"  E joint torques while standing: sum tau^2 {np.sum(ti ** 2):.1f} | {np.sum(tm ** 2):.1f} (Nm)^2, largest "
              f"difference {ti[j]:+.2f} | {tm[j]:+.2f} Nm at {names[j]}")
        for frac in (0.3, 0.5, 0.8):
            act = np.zeros(NJ + 6); act[NJ] = 2 * frac + DEADBAND
            QI, QM = run(0.79, act, 25)
            print(f"  F stand + push x {frac:.1f} weight, 0.5 s: pelvis dx {QI[-1, 0]:+.3f} | {QM[-1, 0]:+.3f} m, "
                  f"pelvis z {QI[-1, 2]:.3f} | {QM[-1, 2]:.3f} m")
        env.close()


if __name__ == "__main__":
    main()
