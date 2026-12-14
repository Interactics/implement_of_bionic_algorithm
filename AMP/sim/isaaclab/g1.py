"""AMP's own G1 asset for Isaac Lab 3.0, from the PINNED MJCF (AMP/third_party/g1/g1.xml), AMP ADR 0001.

Every setting is written out here instead of importing ReActor's asset cfg, so a ReActor ADR cannot change the AMP
baseline. PD gains, effort limits and armature are read from the MJCF (position actuators kp, dampratio = 1).
"""
import mujoco

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from AMP.third_party.pin import HERE as TP, WS

MJCF = TP / "g1/g1.xml"
SCENE = TP / "g1/scene.xml"
USD_DIR = WS / "AMP/outputs/isaaclab/usd"          # converter cache (generated on first run)
ROOT_HEIGHT = 0.79                                  # pelvis height of the MJCF's "stand" keyframe


def joint_table():
    """-> MuJoCo joint names (actuator order = qpos order), per-joint kp, kd, effort limit, armature, q_stand,
    position ctrl range (lo, hi)."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    names, kp, kd, eff, arm, lo, hi = [], {}, {}, {}, {}, [], []
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        n = m.joint(j).name
        names.append(n)
        kp[n] = float(m.actuator_gainprm[i, 0])
        kd[n] = float(-m.actuator_biasprm[i, 2])     # dampratio compiled into biasprm[2] = -kd
        eff[n] = float(m.actuator_forcerange[i, 1])
        arm[n] = float(m.dof_armature[m.jnt_dofadr[j]])
        lo.append(float(m.actuator_ctrlrange[i, 0])); hi.append(float(m.actuator_ctrlrange[i, 1]))
    q_stand = dict(zip(names, m.key("stand").qpos[7:].tolist()))
    return names, kp, kd, eff, arm, q_stand, (lo, hi)


def g1_cfg():
    names, kp, kd, eff, arm, q_stand, _ = joint_table()
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(asset_path=str(MJCF), usd_dir=str(USD_DIR), self_collision=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, ROOT_HEIGHT), joint_pos=q_stand,
                                                   joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.0,
        actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=names, stiffness=kp, damping=kd, joint_effort_limit=eff, armature=arm)},
    )
