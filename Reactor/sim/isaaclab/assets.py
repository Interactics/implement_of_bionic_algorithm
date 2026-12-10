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


def mujoco_joint_table():
    """-> MuJoCo joint names (actuator order = qpos order) and per-joint kp, kd, effort limit, armature, q_stand."""
    m, _ = load()
    names, kp, kd, eff, arm = [], {}, {}, {}, {}
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        n = m.joint(j).name
        names.append(n)
        kp[n] = float(m.actuator_gainprm[i, 0])
        kd[n] = float(-m.actuator_biasprm[i, 2])         # dampratio=1 is compiled into biasprm[2] = -kd
        eff[n] = float(m.actuator_forcerange[i, 1])
        arm[n] = float(m.dof_armature[m.jnt_dofadr[j]])
    q_stand = dict(zip(names, m.key("stand").qpos[7:].tolist()))
    return names, kp, kd, eff, arm, q_stand


def g1_cfg():
    names, kp, kd, eff, arm, q_stand = mujoco_joint_table()
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(
            asset_path=str(MJCF),
            usd_dir=str(USD_DIR),
            self_collision=False,                         # MuJoCo side: collision class geoms vs floor only matter
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.79), joint_pos=q_stand, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.0,
        # ponytail: one implicit PD per joint with the MuJoCo gains; exact joint names are valid regexes.
        actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=names, stiffness=kp, damping=kd, joint_effort_limit=eff, armature=arm)},
    )
