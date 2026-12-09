"""S1a: build the G1 reference g_t = f(m_t, p = 0) for a clip (paper Sec. 5) and render it.

  .venv/bin/python -m Reactor.sim.mujoco.show_reference [dataset/CMU/07/07_01_poses.npz]

Outputs (Reactor/outputs/s1a_reference/): nominal.png (target frames from eqs. 8-11 drawn on the G1 T-pose: must
coincide), <clip>/reference.gif (g_t as a skeleton of the 14 paired frames, with axes, next to the raw source skeleton).
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from Reactor.core import reference as ref
from Reactor.core.motion import APPROX_REST, PARENTS, WS, load_clip, nominal, rest_joints
from Reactor.robots.g1.config import FEET, PAIRS
from Reactor.sim.mujoco.g1 import body_ids, load, nominal_frames

PAIR_PARENT = [-1, 0, 0, 2, 3, 0, 5, 6, 1, 8, 9, 1, 11, 12]  # skeleton over the 14 pairs, for drawing only
OUT = WS / "Reactor/outputs/s1a_reference"


def clip_name(clip):
    """dataset/CMU/07/07_01_poses.npz -> 07_01 (one output folder per clip)."""
    return Path(clip).stem.removesuffix("_poses")


def add(scn, kind, a, b, width, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, float))
    mujoco.mjv_connector(g, kind, width, a, b)
    scn.ngeom += 1


def draw_frames(scn, x, R, parent, rgba, axes=0.08):
    for i, p in enumerate(parent):
        if p >= 0:
            add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, x[p], x[i], 0.012, rgba)
        for k, c in enumerate([(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)]):  # body axes x y z = r g b
            if R is not None:
                add(scn, mujoco.mjtGeom.mjGEOM_ARROW, x[i], x[i] + axes * R[i][:, k], 0.006, c)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    clip = Path(args[0]) if args else WS / "dataset/CMU/07/07_01_poses.npz"
    m = load_clip(clip)
    xs, Rs = nominal(m["J"])
    model, data = load()
    xt, Rt = nominal_frames(model, data)
    src = np.array([j for j, _ in PAIRS])
    c = ref.calibrate(xs, Rs, src, xt, Rt)
    z_nom = ref.vertical(m, c, FEET, xt[FEET, 2])
    p = ref.zero_params(len(PAIRS))
    g = ref.reference(m, c, p, z_nom)

    # end-to-end check against MuJoCo: the source nominal pose must land exactly on the G1 T-pose bodies
    m0 = dict(x=xs[None], R=Rs[None], v=np.zeros_like(xs)[None], w=np.zeros_like(xs)[None])
    g0 = ref.reference(m0, c, p, 0.0)
    b = body_ids(model)
    assert np.allclose(g0["x"][0], data.xpos[b]) and np.allclose(g0["R"][0], data.xmat[b].reshape(-1, 3, 3))

    (OUT / clip_name(clip)).mkdir(parents=True, exist_ok=True)
    cam = mujoco.MjvCamera()
    with mujoco.Renderer(model, 480, 640, max_geom=2000) as r:
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0.8), 2.4, 150, -10
        r.update_scene(data, cam)
        draw_frames(r.scene, g0["x"][0], g0["R"][0], PAIR_PARENT, (1, 0.5, 0, 0.9))
        Image.fromarray(r.render()).save(OUT / "nominal.png")

        model.geom_rgba[:, 3] = 0  # hide the robot for the motion GIF (no robot qpos until IK in S1b)
        model.geom_rgba[0, 3] = 1  # keep the floor
        side = np.array([0, 1.0, 0])
        frames, step = [], max(1, round(m["fps"] / 30))
        for t in range(0, len(g["x"]), step):
            cam.lookat[:] = g["x"][t, 0] + side / 2
            cam.distance, cam.azimuth, cam.elevation = 3.2, 120, -12
            r.update_scene(data, cam)
            draw_frames(r.scene, g["x"][t], g["R"][t], PAIR_PARENT, (1, 0.5, 0, 0.9))
            draw_frames(r.scene, m["x"][t] + side, None, PARENTS, (0.3, 0.6, 1, 0.8))
            frames.append(Image.fromarray(r.render()))
        gif = OUT / clip_name(clip) / "reference.gif"
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=33, loop=0)

    feet_z = g["x"][:, FEET, 2]
    print(f"clip {clip.stem}: {len(g['x'])} frames, scale s = {c['s']:.3f}, z_nom = {z_nom * 100:+.1f} cm")
    print(f"root height {g['x'][:, 0, 2].mean():.3f} m (G1 nominal {xt[0, 2]:.3f}); "
          f"ankle frame height min {feet_z.min() * 100:.1f} cm (nominal {xt[FEET, 2].mean() * 100:.1f}), "
          f"max {feet_z.max() * 100:.1f} cm")
    print(f"wrote {OUT / 'nominal.png'} and {gif}")


if __name__ == "__main__":
    main()
