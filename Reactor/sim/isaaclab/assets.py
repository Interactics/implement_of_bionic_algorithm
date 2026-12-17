"""G1 for Isaac Lab, spawned from the same MJCF the Mac uses (Reactor/robots/g1/g1.xml), not Isaac Lab's G1_CFG.

Isaac Lab's G1_CFG is the older 37-DoF G1 with hands; ours is Menagerie's 29-DoF rev 1.0. Spawning our own MJCF keeps
bodies, joints and masses identical, so the PAIRS, the IK start poses and a MuJoCo-trained checkpoint all carry over.
PD gains, effort limits and armature are read from the MJCF (position actuators kp = 500, dampratio = 1).
"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from Reactor.core.motion import WS
from Reactor.sim.mujoco.g1 import load

MJCF = WS / "Reactor/robots/g1/g1.xml"
USD_DIR = WS / "Reactor/outputs/isaaclab/usd"          # converter cache (generated on first run)


def joint_table(m, stand=None):
    """MuJoCo model -> joint names (actuator order = qpos order) and per-joint kp, kd, effort limit, armature, q_stand.
    kd: dampratio=1 is compiled into biasprm[2] = -kd (G1); if the actuator has none, the passive joint damping."""
    names, kp, kd, eff, arm = [], {}, {}, {}, {}
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        n = m.joint(j).name
        names.append(n)
        kp[n] = float(m.actuator_gainprm[i, 0])
        kd[n] = float(-m.actuator_biasprm[i, 2]) or float(m.dof_damping[m.jnt_dofadr[j]])
        eff[n] = float(m.actuator_forcerange[i, 1])
        arm[n] = float(m.dof_armature[m.jnt_dofadr[j]])
    q = m.key("stand").qpos[7:].tolist() if stand is None else [stand.get(n, 0.0) for n in names]
    return names, kp, kd, eff, arm, dict(zip(names, q))


def mujoco_joint_table():
    """joint_table of the active robot (Reactor.robots.active)."""
    from Reactor.robots.active import STAND
    return joint_table(load()[0], STAND)


def g1_cfg():
    names, kp, kd, eff, arm, q_stand = mujoco_joint_table()
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(
            asset_path=str(MJCF),
            usd_dir=str(USD_DIR),
            self_collision=True,                          # ADR 0012: as in the paper (and the MuJoCo backend); was off
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.79), joint_pos=q_stand, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.0,
        # ponytail: one implicit PD per joint with the MuJoCo gains; exact joint names are valid regexes.
        actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=names, stiffness=kp, damping=kd, joint_effort_limit=eff, armature=arm)},
    )


# ---- ANYmal C (ADR 0013): same idea as the G1, spawned from the Menagerie MJCF the MuJoCo side loads.
ANYMAL_MJCF = WS / "Reactor/robots/anymal_c/anymal_c.xml"
ANYMAL_USD_DIR = WS / "Reactor/outputs/isaaclab/usd_anymal_c"   # own cache dir: a shared one would rehash the G1 USD
ANYMAL_PASSIVE_DAMPING = True      # the converted USD keeps the MJCF joint damping (1 Nms/rad): drive kd must be 0


def anymal_c_cfg(four_legs=False):
    """Gains from the MJCF: position actuators kp = 100, force range 80 Nm, armature 0.
    four_legs: start in the four-legged stand (check_anymal.py); default is the upright nominal pose (ADR 0013)."""
    import mujoco
    from Reactor.robots.anymal_c import config as c
    names, kp, kd, eff, arm, _ = joint_table(mujoco.MjModel.from_xml_path(str(ANYMAL_MJCF)), c.STAND)
    if ANYMAL_PASSIVE_DAMPING:
        kd = {n: 0.0 for n in names}
    w, x, y, z = c.ROOT_QUAT
    pose = dict(pos=(0.0, 0.0, c.STAND4_HEIGHT), rot=(0.0, 0.0, 1.0, 0.0), joint_pos=dict(c.STAND4)) if four_legs else \
        dict(pos=(0.0, 0.0, c.ROOT_HEIGHT), rot=(x, y, z, w), joint_pos={n: c.STAND.get(n, 0.0) for n in names})
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(asset_path=str(ANYMAL_MJCF), usd_dir=str(ANYMAL_USD_DIR), self_collision=True),
        init_state=ArticulationCfg.InitialStateCfg(joint_vel={".*": 0.0}, **pose),
        soft_joint_pos_limit_factor=1.0,
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=names, stiffness=kp, damping=kd,
                                              joint_effort_limit=eff, armature=arm)},
    )


def robot_cfg():
    from Reactor.robots.active import NAME
    return {"g1": g1_cfg, "anymal_c": anymal_c_cfg}[NAME]()
