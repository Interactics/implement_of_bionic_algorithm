"""Play a checkpoint in the Isaac Lab env itself (Newton/MJWarp physics) and save an MP4, headless.

  python -m Reactor.sim.isaaclab.play Reactor/outputs/s2_tracking/is_s2/model_4000.pt [--clips 07_01 05_02]
      [--params .../p_3000.npz] [--out DIR]

Renders with Isaac Lab's Newton GL visualizer (OpenGL via EGL, works without a display and on driver 580; the Kit
RTX renderer is not used). One env per clip, start at frame 0, deterministic policy, until the episode ends
(fall or the 10 s cap), camera following the pelvis. Writes <out>/<clip>.mp4, default <ckpt dir>/isaac_videos/<iter>/.
This is the same physics the policy trains in; ckpt_videos.py shows the MuJoCo replay (sim-to-sim) instead.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from Reactor.train import clip_path, train_cfg

FPS = 50                                            # control rate 20 ms -> one frame per env step
SIDE = np.array([0.0, 1.3, 0.0])                    # --human: source human stands 1.3 m to the robot's left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--clips", nargs="+", default=["07_01", "02_01", "05_02", "05_06", "60_01"])
    ap.add_argument("--params")
    ap.add_argument("--out")
    ap.add_argument("--init", choices=["rsi", "paper"], default="rsi", help="must match the training run (ADR 0010)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--zoom", type=float, default=1.0, help="camera closer by this factor (2 = half the distance)")
    ap.add_argument("--crf", type=int, default=18, help="x264 quality, lower = better (and larger)")
    ap.add_argument("--human", action="store_true", help="draw the source AMASS human (capsules) next to the robot")
    ap.add_argument("--keep-going", action="store_true",
                    help="no termination: record until the clip (or the episode cap) ends, even after a fall")
    ap.add_argument("--full", action="store_true", help="lift the 10 s episode cap: run to the clip end (S4 evaluation)")
    ap.add_argument("--no-wrench", action="store_true", help="helper root wrench forced to 0 (deadband(0) = 0)")
    ap.add_argument("--no-video", action="store_true", help="skip rendering (faster, with --log for S4)")
    ap.add_argument("--start", type=int, default=0, help="source frame to start from (default 0 = clip start)")
    ap.add_argument("--log", action="store_true", help="also save per-step wrench, psi, frame, torso error -> <clip>.npz")
    add_launcher_args(ap)
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    out = Path(a.out) if a.out else ckpt.parent / "isaac_videos" / ckpt.stem.split("_")[1]
    out.mkdir(parents=True, exist_ok=True)

    import imageio_ffmpeg
    from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
    from isaaclab_visualizers.newton.newton_visualizer import _eye_lookat_to_pitch_yaw
    import warp as wp
    from rsl_rl.runners import OnPolicyRunner

    from Reactor.sim.isaaclab.g1_tracking_env import NJ, G1TrackingEnvCfg, make_env

    if len(a.clips) > 1:                            # launch_simulation once per process -> one process per clip
        import sys
        rest = [x for x in sys.argv[1:] if x not in a.clips and x != "--clips"]
        for clip in a.clips:
            subprocess.run([sys.executable, "-m", "Reactor.sim.isaaclab.play", *rest, "--clips", clip, "--out", str(out)])
        return
    for clip in a.clips:
        cfg = G1TrackingEnvCfg()
        cfg.init = a.init
        cfg.sim.physics.load_visual_shapes = True    # training skips the visual meshes (only foot spheres collide)
        cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(
            headless=True, window_width=a.width, window_height=a.height, enable_markers=False,
            enable_live_plots=False, background_color=(0.30, 0.55, 0.82))
        with launch_simulation(cfg, a):
            env, venv = make_env(cfg, [clip_path(clip)], 1)
            if a.params:
                z = np.load(a.params)
                env.set_params(dict(pos=z["pos"], ori=z["ori"], z=float(z["z"])))
                env.refresh_ik()
            runner = OnPolicyRunner(venv, train_cfg(24), log_dir=None, device=env.device)
            runner.load(str(ckpt))
            policy = runner.get_inference_policy(device=env.device)
            viz = env.sim.visualizers[0]
            env.fixed_start = a.start              # frame 0 = clip start, as eval_tracking does
            tag = f"_f{a.start}" if a.start else ""
            env.no_term = a.keep_going
            if a.full:
                env.cfg.episode_length_s = 1e6     # max_episode_length is derived from it (DirectRLEnv property)
            if a.no_wrench:
                tag += "_nowrench"
            if a.human:
                from Reactor.sim.isaaclab.show_amass import human_capsules
                hx = env.clips[0]["m"]["x"] + env.scene.env_origins[0].cpu().numpy() + SIDE
            venv.reset()
            obs = venv.get_observations()
            ff = None if a.no_video else subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                   str(out / f"{clip}{tag}.mp4")], stdin=subprocess.PIPE)
            n, fell, fell_at = 0, False, None
            log, qlog = [], []
            with torch.inference_mode():
                while True:
                    act = policy(obs)
                    if a.no_wrench and float(env._psi()[0]) >= 1.0:   # the entry phase (psi < 1) may use it, as in the paper
                        act[:, NJ:] = 0.0
                    obs, _, done, extras = venv.step(act)
                    if bool(done[0]):
                        fell = not bool(extras.get("time_outs", torch.zeros(1))[0])
                        break
                    if a.keep_going and bool(env.would_fail[0]) and fell_at is None:
                        fell_at = n / FPS
                    if a.log:
                        log.append(np.concatenate([env.wrench[0].cpu().numpy(), [float(env._psi()[0]),
                                   float(env._frame(env.episode_length_buf)[0]), float(env.err_pos[0].mean()),
                                   float(env.would_fail[0]),
                                   float(env.robot.data.root_link_pos_w.torch[0, 2])]]))
                        d = env.robot.data       # MuJoCo qpos layout: root xyz (env frame), quat wxyz, joints in MJCF order
                        rq = d.root_link_quat_w.torch[0].cpu().numpy()
                        qlog.append(np.concatenate([(d.root_link_pos_w.torch[0] - env.scene.env_origins[0]).cpu().numpy(),
                                                    rq[[3, 0, 1, 2]], d.joint_pos.torch[0, env.mj2il].cpu().numpy()]))
                    if a.no_video:
                        n += 1
                        continue
                    p = env.robot.data.root_link_pos_w.torch[0].cpu().numpy()
                    look = (float(p[0]), float(p[1]), max(float(p[2]), 0.5) - 0.1)
                    eye = (look[0] + 1.7 / a.zoom, look[1] - 1.7 / a.zoom, look[2] + 0.5 / a.zoom)
                    if a.human:                    # source frame the reference is at now (paused while psi < 1)
                        f = int(env._frame(env.episode_length_buf)[0])
                        xf, sc, col = human_capsules(hx[f])
                        viz._viewer.log_capsules("/human", None, xf, sc, col, None)
                        look = (look[0], look[1] + SIDE[1] / 2, look[2])
                        eye = (look[0] + 2.6, look[1] - 2.6, look[2] + 0.6)
                    pitch, yaw = _eye_lookat_to_pitch_yaw(eye, look)
                    viz._viewer.set_camera(wp.vec3(*eye), pitch, yaw)
                    env.sim.render()
                    frame = viz.render_rgb_array()
                    ff.stdin.write(np.ascontiguousarray(frame[..., :3]).astype(np.uint8).tobytes())
                    n += 1
            if ff is not None:
                ff.stdin.close()
                ff.wait()
            if a.log:   # columns: fx fy fz [N], tx ty tz [Nm] (world, pelvis), psi, frame, body err [m], failed, pelvis z [m]
                pk = dict(p_pos=env.p["pos"], p_ori=env.p["ori"], p_z=env.p["z"]) if a.params else {}   # for s4_isaac
                np.savez(out / f"{clip}{tag}.npz", log=np.array(log), qpos=np.array(qlog), dt=1 / FPS, **pk,
                         fell=fell or fell_at is not None, clip_s=float(env.clips[0]["T"] / env.clips[0]["fps"]))
            if fell_at is not None:
                fell, n_end = True, n
                print(f"{clip}: FELL at {fell_at:.2f} s (kept recording to {n_end / FPS:.2f} s) -> {out / f"{clip}{tag}.mp4"}",
                      flush=True)
            else:
                print(f"{clip}: {'FELL' if fell else 'ok'} after {n / FPS:.2f} s -> {out / f"{clip}{tag}.mp4"}", flush=True)
            env.close()


if __name__ == "__main__":
    main()
