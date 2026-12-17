"""MuJoCo side of the active robot (G1 by default, ADR 0013): load the model, put it in the nominal pose, read body
frames as plain arrays for core/. (File name kept from the G1-only days.)"""
import mujoco
import numpy as np

from Reactor.robots.active import FEET, FOOT_POINT, PAIRS, ROOT_HEIGHT, ROOT_QUAT, TPOSE, VIRTUAL, XML


def load():
    model = mujoco.MjModel.from_xml_path(str(XML))
    return model, mujoco.MjData(model)


def body_ids(model):
    return np.array([model.body(name).id for _, name in PAIRS])


def nominal_frames(model, data):
    """Nominal pose (config TPOSE, ROOT_QUAT) standing on the floor -> paired body frames xt (B,3), Rt (B,3,3).
    Bodies in VIRTUAL are then rotated about the world x axis around their pivot body (calibration only)."""
    mujoco.mj_resetData(model, data)
    data.qpos[2], data.qpos[3:7] = ROOT_HEIGHT, ROOT_QUAT
    for joint, q in TPOSE.items():
        data.qpos[model.jnt_qposadr[model.joint(joint).id]] = q
    mujoco.mj_kinematics(model, data)
    b = body_ids(model)
    xt, Rt = data.xpos[b].copy(), data.xmat[b].reshape(-1, 3, 3).copy()
    for k, (_, name) in enumerate(PAIRS):
        if name in VIRTUAL:
            pivot, ang = VIRTUAL[name]
            c, s = np.cos(ang), np.sin(ang)
            Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            x0 = data.xpos[model.body(pivot).id]
            xt[k], Rt[k] = x0 + Rx @ (xt[k] - x0), Rx @ Rt[k]
    return xt, Rt


def foot_points(model, data):
    """-> (offset (F,3) of the foot point in the foot pair's body frame, nominal height (F,)) or (None, None).
    FOOT_POINT robots have no foot body: the foot is the sphere geom on the body of the FEET pairs."""
    if not FOOT_POINT:
        return None, None
    off, h = [], []
    for f in FEET:
        body = model.body(PAIRS[f][1]).id
        g = [i for i in range(model.ngeom) if model.geom_bodyid[i] == body
             and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
        assert len(g) == 1, f"{PAIRS[f][1]}: expected one foot sphere, found {len(g)}"
        off.append(model.geom_pos[g[0]].copy()); h.append(model.geom_size[g[0], 0])
    return np.array(off), np.array(h)


def feet_spec(model, data, xt):
    """-> (h_feet, foot_off) for reference.vertical: nominal foot heights and the foot point offsets (or None)."""
    off, h = foot_points(model, data)
    return (xt[FEET, 2], None) if off is None else (h, off)


def build_reference(clip, model, data, p=None):
    """Clip path -> (motion m, calibration c, reference g, z_nom, nominal target frames xt) with params p (default 0)."""
    from Reactor.core import reference as ref
    from Reactor.core.motion import load_clip, nominal

    m = load_clip(clip)
    xs, Rs = nominal(m["J"])
    xt, Rt = nominal_frames(model, data)
    c = ref.calibrate(xs, Rs, np.array([j for j, _ in PAIRS]), xt, Rt)
    p = ref.zero_params(len(PAIRS)) if p is None else p
    h_feet, off = feet_spec(model, data, xt)
    z_nom = ref.vertical(m, c, FEET, h_feet, p, off)         # ADR 0011: z_nom follows p
    g = ref.reference(m, c, p, z_nom)
    return m, c, g, z_nom, xt
