"""AMASS source motion in the Newton GL renderer (the one Isaac Lab uses, see play.py): capsule human, MP4 out.

  python -m Reactor.sim.isaaclab.show_amass [07_01 02_01 ...]      # default: all 5 clips

No simulation and no asset: the 22 AMASS joints (approximate SMPL skeleton, ADR 0002) are drawn every frame as one
capsule per bone plus a head sphere, kinematically. Output: Reactor/outputs/s1a_reference/<clip>/source_isaac.mp4
(960x540, 30 fps, crf 18).
"""
import os
import subprocess
import sys

os.environ.setdefault("PYGLET_HEADLESS", "1")    # EGL, no display (same as Isaac Lab when DISPLAY is unset)
import pyglet  # noqa: E402

pyglet.options["headless"] = True
import imageio_ffmpeg  # noqa: E402
import newton  # noqa: E402
import newton.viewer  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from Reactor.core.motion import PARENTS, WS, load_clip  # noqa: E402
from Reactor.sim.mujoco.render_reference import CLIPS, HUMAN, RADIUS  # noqa: E402

W, H, FPS = 960, 540, 30


def z_to(d):
    """Unit quaternion (xyzw) rotating +z onto direction d."""
    d = d / (np.linalg.norm(d) + 1e-9)
    a = np.cross([0, 0, 1.0], d)
    c = d[2]
    if np.linalg.norm(a) < 1e-8:
        return (0, 0, 0, 1.0) if c > 0 else (1.0, 0, 0, 0)
    q = np.array([*a, 1 + c])
    return tuple(q / np.linalg.norm(q))


def human_capsules(x):
    """22 joint positions (22,3) -> warp arrays (xforms, scales (r, r, half height), colors) for log_capsules,
    one capsule per bone plus a short fat one as the head."""
    xfs, scl = [], []
    for i, p in enumerate(PARENTS):
        if p >= 0:
            a, b = x[p], x[i]
            xfs.append(wp.transform(tuple((a + b) / 2), z_to(b - a)))
            scl.append(wp.vec3(RADIUS[i], RADIUS[i], np.linalg.norm(b - a) / 2))
    up = x[15] - x[12]
    up = up / (np.linalg.norm(up) + 1e-9)
    xfs.append(wp.transform(tuple(x[15] + 0.06 * up), z_to(up)))
    scl.append(wp.vec3(0.1, 0.1, 1e-3))
    return (wp.array(xfs, dtype=wp.transform), wp.array(scl, dtype=wp.vec3),
            wp.array([wp.vec3(*HUMAN[:3])] * len(xfs), dtype=wp.vec3))


def render(viewer, clip):
    m = load_clip(WS / f"dataset/CMU/{CLIPS[clip]}_poses.npz")
    x = m["x"]
    out = WS / f"Reactor/outputs/s1a_reference/{clip}/source_isaac.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    floor = wp.array([wp.transform((0, 0, 0), (0, 0, 0, 1))], dtype=wp.transform)
    for k, t in enumerate(np.arange(0, len(x), m["fps"] / FPS).astype(int)):
        viewer.begin_frame(k / FPS)
        viewer.log_shapes("/floor", newton.GeoType.PLANE, (20.0, 20.0), floor,
                          wp.array([wp.vec3(0.35, 0.38, 0.42)], dtype=wp.vec3))
        viewer.log_capsules("/bones", None, *human_capsules(x[t]), None)
        look = x[t, 0] * np.array([1, 1, 0]) + np.array([0, 0, 0.9])
        eye = look + np.array([2.2, -2.2, 0.6])
        d = look - eye
        yaw = np.degrees(np.arctan2(d[1], d[0]))
        pitch = np.degrees(np.arctan2(d[2], np.linalg.norm(d[:2])))
        viewer.set_camera(wp.vec3(*eye), float(pitch), float(yaw))
        viewer.end_frame()
        ff.stdin.write(viewer.get_frame().numpy()[:H, :W, :3].tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"{clip}: {len(x) / m['fps']:.1f} s -> {out}")


if __name__ == "__main__":
    viewer = newton.viewer.ViewerGL(width=W, height=H, headless=True)
    for c in sys.argv[1:] or CLIPS:
        render(viewer, c)
    viewer.close()
