"""AMP figures and videos (CPU).

  python -m AMP.viz curves AMP/outputs/runs/<run> AMP/outputs/<run>/curves.png      # TensorBoard scalars -> PNG
  python -m AMP.viz video ROLLOUT.npz OUT.mp4                                        # MuJoCo (EGL) render of a rollout

Video: the pinned G1 scene (AMP/third_party/g1/scene.xml) replays the rollout qpos (MuJoCo order, 50 Hz) with a
camera that follows the pelvis; H.264 via imageio-ffmpeg. Needs MUJOCO_GL=egl when headless (set here by default).
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from AMP.third_party.pin import HERE as TP

TAGS = [("/amp/r_task", "task reward r_g (step mean)"), ("/amp/r_style", "style reward r_s (step mean)"),
        ("Training/mean_episode_length", "episode length [steps]"), ("AMP/loss", "discriminator loss"),
        (("AMP/d_ref", "AMP/d_pol"), "D(reference) / D(policy)"), ("Optimizer/learning_rate", "learning rate"),
        ("Model/mean_policy_std", "policy action std"), (("/task/err_v_xy", "/task/err_w_z"),
                                                          "command error |v_xy| [m/s] / |w_z| [rad/s]")]


def scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out = {}
    for f in sorted(Path(run_dir).glob("events*")):
        e = EventAccumulator(str(f), size_guidance={"scalars": 0})
        e.Reload()
        for t in e.Tags()["scalars"]:
            ev = e.Scalars(t)
            out[t] = (np.array([x.step for x in ev]), np.array([x.value for x in ev]))
    return out


def curves(run_dir, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = scalars(run_dir)
    fig, axs = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for ax, (tag, title) in zip(axs.flat, TAGS):
        for t in (tag if isinstance(tag, tuple) else (tag,)):
            if t in s:
                ax.plot(*s[t], lw=1, label=t.split("/")[-1])
        if isinstance(tag, tuple):
            ax.legend(frameon=False, fontsize=8)
        if "learning_rate" in str(tag):
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"AMP {Path(run_dir).name}", fontsize=12)
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120)
    return s


def video(npz, mp4, W=640, H=480, fps=25):
    import imageio_ffmpeg
    import mujoco
    z = np.load(npz)
    Q = z["qpos"]
    dt = float(z["dt"]) if "dt" in z.files else 1.0 / float(z["fps"])
    model = mujoco.MjModel.from_xml_path(str(TP / "g1/scene.xml"))
    data = mujoco.MjData(model)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    cam, step = mujoco.MjvCamera(), max(1, round(1 / (dt * fps)))
    with mujoco.Renderer(model, H, W, max_geom=2000) as r:
        for t in range(0, len(Q), step):
            data.qpos[:] = Q[t]
            mujoco.mj_kinematics(model, data)
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = Q[t, :3] - [0, 0, 0.1], 3.0, 120, -12
            r.update_scene(data, cam)
            ff.stdin.write(r.render().tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    cmd, a, b = sys.argv[1:4]
    if cmd == "curves":
        curves(a, b)
    elif cmd == "video":
        video(a, b)
    print(b)
