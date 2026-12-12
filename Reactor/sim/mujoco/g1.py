"""MuJoCo side of the G1: load the model, put it in the nominal pose, read body frames as plain arrays for core/."""
import mujoco
import numpy as np

from Reactor.robots.g1.config import PAIRS, ROOT_HEIGHT, TPOSE
from Reactor.core.motion import WS

XML = WS / "Reactor/robots/g1/scene.xml"


def load():
    model = mujoco.MjModel.from_xml_path(str(XML))
    return model, mujoco.MjData(model)


def body_ids(model):
    return np.array([model.body(name).id for _, name in PAIRS])


def nominal_frames(model, data):
    """T-pose (config.TPOSE) standing on the floor -> paired body frames xt (B,3), Rt (B,3,3)."""
    mujoco.mj_resetData(model, data)
    data.qpos[2], data.qpos[3] = ROOT_HEIGHT, 1.0
    for joint, q in TPOSE.items():
        data.qpos[model.jnt_qposadr[model.joint(joint).id]] = q
    mujoco.mj_kinematics(model, data)
    b = body_ids(model)
    return data.xpos[b].copy(), data.xmat[b].reshape(-1, 3, 3).copy()


def build_reference(clip, model, data, p=None):
    """Clip path -> (motion m, calibration c, reference g, z_nom, nominal target frames xt) with params p (default 0)."""
    from Reactor.core import reference as ref
    from Reactor.core.motion import load_clip, nominal
    from Reactor.robots.g1.config import FEET

    m = load_clip(clip)
    xs, Rs = nominal(m["J"])
    xt, Rt = nominal_frames(model, data)
    c = ref.calibrate(xs, Rs, np.array([j for j, _ in PAIRS]), xt, Rt)
    p = ref.zero_params(len(PAIRS)) if p is None else p
    z_nom = ref.vertical(m, c, FEET, xt[FEET, 2], p)         # ADR 0011: z_nom follows p
    g = ref.reference(m, c, p, z_nom)
    return m, c, g, z_nom, xt
