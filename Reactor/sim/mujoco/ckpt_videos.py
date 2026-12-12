"""Progress videos while training runs: every --every iterations, play the checkpoint in MuJoCo on each clip.

  python -m Reactor.sim.mujoco.ckpt_videos is_s2 is_s3 [--every 1000] [--clips 07_01 02_01 ...] [--watch]

For each run in Reactor/outputs/s2_tracking/<run>/ and each checkpoint iteration that is a multiple of --every
(plus the last one when the run ends), writes
  videos/<iter>/<clip>.mp4   robot + orange reference (same view as eval_tracking's overlay.gif), 30 fps
  videos/metrics.csv         one row per (iter, clip): fell, seconds survived, body error, root force, Tab. 3 metrics
S3 runs (p_*.npz present) track g(p) with the newest p at or before that iteration, as eval_tracking --params does.
Runs on the CPU (MuJoCo + EGL rendering), so it does not slow the GPU training much. Needs MUJOCO_GL=egl headless.
--watch keeps polling until the tmux session of each run has ended.
--isaac also renders the same checkpoint in the Isaac Lab env (Newton GL, Reactor/sim/isaaclab/play.py) into
videos/<iter>/isaac/<clip>.mp4 (robot only, no reference overlay; uses the GPU briefly with 1 env).
"""
import argparse
import csv
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from Reactor.core import metrics  # noqa: E402
from Reactor.core.motion import WS  # noqa: E402
from Reactor.sim.mujoco.eval_tracking import rollout  # noqa: E402
from Reactor.sim.mujoco.g1 import build_reference  # noqa: E402
from Reactor.sim.mujoco.kinematic_baseline import PAIR_PARENT, draw_frames, probe  # noqa: E402
from Reactor.sim.mujoco.tracking_env import DT  # noqa: E402
from Reactor.train import clip_path  # noqa: E402

ROOT = WS / "Reactor/outputs/s2_tracking"
CLIPS = ["07_01", "02_01", "05_02", "05_06", "60_01"]
H, W, FPS = 360, 480, 30
INIT = "rsi"


def mp4(model, data, Q, g, fps, path):
    """Same camera and reference overlay as kinematic_baseline.render, but H.264 instead of a GIF (10x smaller)."""
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    cam, step = mujoco.MjvCamera(), max(1, round(fps / FPS))
    with mujoco.Renderer(model, H, W, max_geom=2000) as r:
        for t in range(0, len(Q), step):
            data.qpos[:] = Q[t]
            mujoco.mj_kinematics(model, data)
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = Q[t, :3] - [0, 0, 0.1], 2.6, 120, -12
            r.update_scene(data, cam)
            draw_frames(r.scene, g["x"][t], None, PAIR_PARENT, (1, 0.5, 0, 0.9))
            ff.stdin.write(r.render().tobytes())
    ff.stdin.close()
    ff.wait()


def params_file(run_dir, it):
    ps = sorted((int(re.findall(r"\d+", f.stem)[0]), f) for f in run_dir.glob("p_*.npz"))
    ps = [f for i, f in ps if i <= it]
    return ps[-1] if ps else None


def params_at(run_dir, it):
    pf = params_file(run_dir, it)
    if pf is None:
        return None
    z = np.load(pf)
    return dict(pos=z["pos"], ori=z["ori"], z=float(z["z"]))


def isaac(run_dir, it, clips, out):
    cmd = ["python", "-m", "Reactor.sim.isaaclab.play", str(run_dir / f"model_{it}.pt"), "--clips", *clips,
           "--out", str(out / "isaac")]
    pf = params_file(run_dir, it)
    if pf is not None:
        cmd += ["--params", str(pf)]
    if INIT != "rsi":
        cmd += ["--init", INIT]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "yes"})
    for line in r.stdout.splitlines():
        if line.split(":")[0] in clips:
            print(f"{run_dir.name} it {it} isaac {line}", flush=True)


def evaluate(run_dir, it, clips, with_isaac=False):
    out = run_dir / "videos" / str(it)
    out.mkdir(parents=True, exist_ok=True)
    p, rows = params_at(run_dir, it), []
    for clip in clips:
        env, Q, Wr, frames, err, fell, err_p = rollout(run_dir / f"model_{it}.pt", clip, p)
        c, model, data = env.clips[0], env.model, env.datas[0]
        mp4(model, data, Q, {"x": c["g"]["x"][frames]}, 1 / DT, out / f"{clip}.mp4")
        m = build_reference(clip_path(clip), model, data)[0]
        contact = metrics.reference_contact(m["x"], m["fps"])[frames]
        res = metrics.table(*probe(model, data, Q), contact, 1 / DT)
        rows.append(dict(iter=it, clip=clip, fell=int(fell), survived_s=round(len(Q) * DT, 2),
                         clip_s=round(c["T"] / c["fps"], 2), body_err_cm=round(err.mean() * 100, 2),
                         root_force_pct=round(np.abs(Wr[:, :3]).sum(1).mean() / (33.3 * 9.81) * 100, 2),
                         **{k: round(float(v), 3) for k, v in res.items()}))
        print(f"{run_dir.name} it {it} {clip}: {'FELL' if fell else 'ok'} {rows[-1]['survived_s']}/"
              f"{rows[-1]['clip_s']} s, err {rows[-1]['body_err_cm']} cm", flush=True)
    f = run_dir / "videos/metrics.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    if with_isaac:
        isaac(run_dir, it, clips, out)


def running(run):
    return subprocess.run(["tmux", "has-session", "-t", run], capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--clips", nargs="+", default=CLIPS)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--isaac", action="store_true")
    ap.add_argument("--init", default="rsi", help="init of the runs, passed to play.py (the MuJoCo replay always starts "
                    "from the IK pose with psi = 1, i.e. tracking mode)")
    a = ap.parse_args()
    global INIT
    INIT = a.init
    while True:
        for run in a.runs:
            d = ROOT / run
            its = sorted(int(f.stem.split("_")[1]) for f in d.glob("model_*.pt"))
            if not its:
                continue
            want = [i for i in its if i % a.every == 0 and i > 0]
            if not running(run):
                want.append(its[-1])                       # final checkpoint once the run has ended
            for it in want:
                if not (d / "videos" / str(it)).exists():
                    time.sleep(5)                          # let a just-written checkpoint finish saving
                    evaluate(d, it, a.clips, a.isaac)
        if not a.watch or not any(running(r) for r in a.runs):
            break
        time.sleep(120)


if __name__ == "__main__":
    main()
