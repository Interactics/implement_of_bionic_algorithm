"""PINNED COPY (AMP/third_party/pin.py): functions copied verbatim from Reactor/sim/mujoco/kinematic_baseline.py. Do not edit; re-pin instead."""
import mujoco
import numpy as np

from .config import FEET, PAIRS


def ancestors(model, b):
    out = set()
    while b:
        out.add(b)
        b = model.body_parentid[b]
    return out


def probe(model, data, Q):
    """Per frame: deepest floor penetration, deepest self-penetration (bodies on one chain ignored), foot xy, foot gap."""
    floor = model.geom("floor").id
    chain = [ancestors(model, b) for b in range(model.nbody)]
    feet = [[g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(PAIRS[f][1]).id
             and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for f in FEET]
    T = len(Q)
    ground, self_pen, gap, xy = np.zeros(T), np.zeros(T), np.zeros((T, 2)), np.zeros((T, 2, 2))
    for t, q in enumerate(Q):
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        for c in data.contact[:data.ncon]:
            if c.dist >= 0:
                continue
            if floor in (c.geom1, c.geom2):
                ground[t] = max(ground[t], -c.dist)
            else:
                b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
                if b1 not in chain[b2] and b2 not in chain[b1]:
                    self_pen[t] = max(self_pen[t], -c.dist)
        for s, f in enumerate(feet):
            gap[t, s] = min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in f)
            xy[t, s] = data.geom_xpos[f, :2].mean(0)
    return ground, self_pen, xy, gap
