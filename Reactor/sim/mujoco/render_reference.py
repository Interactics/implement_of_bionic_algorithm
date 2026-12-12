"""Reference videos: source human (capsule body) next to the G1 reference g_t (orange frames) on the IK pose.

  MUJOCO_GL=egl python -m Reactor.sim.mujoco.render_reference [07_01 02_01 ...]   # default: all 5 clips

Left: AMASS joints (approximate SMPL skeleton, ADR 0002) drawn as a body of capsules, blue, with a head sphere.
Right: G1 at the S1b IK solution (needs Reactor/outputs/s1b_ik/<clip>/ik.npz), half transparent, with the 14 reference
frames g_t (p = 0) as an orange skeleton plus axes. Output: Reactor/outputs/s1a_reference/<clip>/reference.mp4
(960x540, 30 fps, crf 18). No SMPL mesh: the body model is not downloaded (ADR 0002).
"""
import subprocess
import sys

import imageio_ffmpeg
import mujoco
import numpy as np

from Reactor.core.motion import PARENTS, WS
from Reactor.sim.mujoco.g1 import build_reference, load
from Reactor.sim.mujoco.show_reference import PAIR_PARENT, add, draw_frames

W, H, FPS = 960, 540, 30
CLIPS = {"07_01": "07/07_01", "02_01": "02/02_01", "05_02": "05/05_02", "05_06": "05/05_06", "60_01": "60/60_01"}
SIDE = np.array([0.0, 1.3, 0.0])           # human stands 1.3 m to the robot's left
HUMAN = (0.25, 0.55, 0.95, 1.0)
# capsule radius per child joint (SMPL order, see motion.NAMES): legs, spine, neck/collars, arms
RADIUS = [0, .07, .07, .09, .055, .055, .10, .045, .045, .11, .035, .035, .05, .05, .05, .05, .045, .045,
          .04, .04, .035, .035]


def draw_human(scn, x):
    for i, p in enumerate(PARENTS):
        if p >= 0:
            add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, x[p], x[i], RADIUS[i], HUMAN)
    up = x[15] - x[12]
    head = x[15] + 0.06 * up / (np.linalg.norm(up) + 1e-9)
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.1), head,
                            np.eye(3).flatten(), np.array(HUMAN))
        scn.ngeom += 1


def render(clip):
    model, data = load()
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    m, _, g, _, _ = build_reference(WS / f"dataset/CMU/{CLIPS[clip]}_poses.npz", model, data)
    Q = np.load(WS / f"Reactor/outputs/s1b_ik/{clip}/ik.npz")["qpos"]
    model.geom_rgba[1:, 3] *= 0.45            # see the reference frames through the robot; geom 0 is the floor
    out = WS / f"Reactor/outputs/s1a_reference/{clip}/reference.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    cam = mujoco.MjvCamera()
    n = min(len(Q), len(g["x"]), len(m["x"]))
    with mujoco.Renderer(model, H, W, max_geom=3000) as r:
        for t in np.arange(0, n, m["fps"] / FPS).astype(int):
            data.qpos[:] = Q[t]
            mujoco.mj_forward(model, data)
            cam.lookat[:] = g["x"][t, 0] + SIDE / 2 + np.array([0, 0, -0.1])
            cam.distance, cam.azimuth, cam.elevation = 3.8, 165, -12
            r.update_scene(data, cam)
            draw_frames(r.scene, g["x"][t], g["R"][t], PAIR_PARENT, (1, 0.5, 0, 1))
            draw_human(r.scene, m["x"][t] + SIDE)
            ff.stdin.write(r.render().tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"{clip}: {n / m['fps']:.1f} s -> {out}")


if __name__ == "__main__":
    for c in sys.argv[1:] or CLIPS:
        render(c)
