"""S1b: kinematic baseline on G1. Reference g_t (p = 0) -> IK -> qpos_t, Tab. 3 metrics, robot-over-reference GIF.

  .venv/bin/python -m Reactor.sim.mujoco.kinematic_baseline [clip.npz ...] [--no-gif]   # default: all 5 CMU clips

Writes Reactor/outputs/s1b_ik/<clip>/: ik.npz (qpos, fps, source, z_nom, IK errors), overlay.gif (robot + orange g_t),
robot.gif (robot only).
qpos_t is also the starting point for S2 (reference state initialization).
"""
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from Reactor.core import metrics
from Reactor.core.motion import WS
from Reactor.robots.active import FEET, PAIRS, SUFFIX
from Reactor.sim.mujoco import ik
from Reactor.sim.mujoco.g1 import build_reference, load
from Reactor.sim.mujoco.show_reference import PAIR_PARENT, clip_name, draw_frames

OUT = WS / f"Reactor/outputs/s1b_ik{SUFFIX}"          # other robots: s1b_ik_<name> (ADR 0013)
CLIPS = ["02/02_01", "07/07_01", "05/05_02", "05/05_06", "60/60_01"]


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


def render(model, data, Q, g, fps, path):
    """GIF of the robot; g=None leaves out the orange reference."""
    cam = mujoco.MjvCamera()
    frames, step = [], max(1, round(fps / 30))
    with mujoco.Renderer(model, 360, 480, max_geom=2000) as r:
        for t in range(0, len(Q), step):
            data.qpos[:] = Q[t]
            mujoco.mj_kinematics(model, data)
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = Q[t, :3] - [0, 0, 0.1], 2.6, 120, -12
            r.update_scene(data, cam)
            if g is not None:
                draw_frames(r.scene, g["x"][t], None, PAIR_PARENT, (1, 0.5, 0, 0.9))
            frames.append(Image.fromarray(r.render()))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=33, loop=0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    clips = [Path(a) for a in args] or [WS / f"dataset/CMU/{c}_poses.npz" for c in CLIPS]
    model, data = load()
    rows = []
    for clip in clips:
        m, c, g, z_nom, _ = build_reference(clip, model, data)
        t0 = time.time()
        Q, ex, er = ik.solve(model, data, g)
        t_ik = time.time() - t0
        res = metrics.table(*probe(model, data, Q), metrics.reference_contact(m["x"], m["fps"]), m["fps"])
        out = OUT / clip_name(clip)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "ik.npz", qpos=Q, fps=m["fps"], source=str(clip.resolve().relative_to(WS)), z_nom=z_nom,
                 err_pos=ex, err_rot=er)
        if "--no-gif" not in sys.argv:
            render(model, data, Q, g, m["fps"], out / "overlay.gif")
            render(model, data, Q, None, m["fps"], out / "robot.gif")
        rows.append((clip.stem, len(Q), t_ik, ex.mean() * 100, ex.max() * 100, np.degrees(er.mean()), res))
    print(f"{'clip':12s} {'frames':>6s} {'IK s':>5s} | {'pos err mean/max cm':>19s} {'rot deg':>7s} | "
          f"{'contact':>7s} {'ground time/cm':>14s} {'self time/cm':>13s} {'slide cm/s':>10s} {'float cm':>8s}")
    for name, T, t_ik, em, ex_, er_, r in rows:
        print(f"{name:12s} {T:6d} {t_ik:5.0f} | {em:9.1f} / {ex_:6.1f}  {er_:7.1f} | {r['contact_frac']:7.2f} "
              f"{r['ground_time']:6.2f} / {r['ground_cm']:4.1f}  {r['self_time']:5.2f} / {r['self_cm']:4.1f} "
              f"{r['slide_cm_s']:10.1f} {r['float_cm']:8.1f}")


if __name__ == "__main__":
    main()
