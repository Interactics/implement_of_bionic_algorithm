"""S1b IK result as a plain vertical video (1080x1920, 30 fps, Reels size), robot only, no overlays.

  .venv/bin/python -m Reactor.sim.mujoco.reel [clip]      # default 05_02 -> Reactor/outputs/s1b_ik/05_02/reel.mp4
"""
import subprocess
import sys

import mujoco
import numpy as np

from Reactor.core.motion import WS
from Reactor.sim.mujoco.g1 import load

W, H, FPS = 1080, 1920, 30


def main():
    clip = sys.argv[1] if len(sys.argv) > 1 else "05_02"
    out_dir = WS / f"Reactor/outputs/s1b_ik/{clip}"
    r = np.load(out_dir / "ik.npz")
    Q, fps = r["qpos"], float(r["fps"])
    model, data = load()
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    cam = mujoco.MjvCamera()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(out_dir / "reel.mp4")], stdin=subprocess.PIPE)
    idx = np.arange(0, len(Q), fps / FPS).astype(int)
    with mujoco.Renderer(model, H, W) as rnd:
        for t in idx:
            data.qpos[:] = Q[t]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = Q[t, :3] - [0, 0, 0.1], 3.0, 120, -12
            rnd.update_scene(data, cam)
            ff.stdin.write(rnd.render().tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out_dir / 'reel.mp4'} ({len(idx) / FPS:.1f} s)")


if __name__ == "__main__":
    main()
