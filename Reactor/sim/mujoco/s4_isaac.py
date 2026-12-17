"""S4 from Isaac Lab rollouts: Tab. 3 metrics on the qpos that play.py --log recorded in the training physics.

  # 1) workstation, Isaac Lab venv: one rollout per method, clip (and --no-wrench), full clip, no video
  python -m Reactor.sim.isaaclab.play <ckpt> [--params p.npz] --init paper --full --log --no-video --out <dir>/<NAME>
  # 2) metrics (MuJoCo kinematics only, same probe as the IK baseline and eval_tracking)
  python -m Reactor.sim.mujoco.s4_isaac <dir> [--out Reactor/outputs/s4/isaac]

<dir>/<NAME>/<clip>[_nowrench].npz -> rows "NAME" / "NAME no-wrench" next to IK, written with s4_compare.write
(table.md, results.csv, s4.png). Frames with psi < 1 (the paper's entry phase) are left out of every metric; survival is
the tracked time after psi = 1 over the clip length. Body error is against the original reference g(0) (source
fidelity), as in eval_tracking.
ADR 0012: also body error against the reference the policy was trained on, g(p), and the upper loss L (eq. 17, the
paper's Fig. 6 measure). p comes from the rollout file (play.py --params stores it) or, for older rollouts, from
--params NAME=p.npz; without either p = 0. IK is resampled to the policies' 50 Hz; sliding/floating are also given for
the strict flat-foot reference contact (core/metrics.py).
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from Reactor.core import metrics, upper
from Reactor.core.motion import WS, log_so3
from Reactor.robots.active import MASS
from Reactor.sim.mujoco.eval_tracking import load_params
from Reactor.sim.mujoco.eval_tracking import ik_metrics
from Reactor.sim.mujoco.g1 import body_ids, build_reference, load
from Reactor.sim.mujoco.kinematic_baseline import probe
from Reactor.sim.mujoco.s4_compare import write
from Reactor.train import clip_path

DT = 0.02


def isaac_metrics(npz, clip, model, data, g0, m, p=None):
    z = np.load(npz)
    if "p_pos" in z:                                         # stored by play.py --params (ADR 0012)
        p = dict(pos=z["p_pos"], ori=z["p_ori"], z=float(z["p_z"]))
    gp = g0 if p is None else build_reference(clip_path(clip), model, data, p)[2]
    L, Q = z["log"], z["qpos"]
    keep = L[:, 6] >= 1.0                                    # psi = 1: tracking is active
    L, Q = L[keep], Q[keep]
    frames = L[:, 7].astype(int)
    b = body_ids(model)
    err, err_p, L_up = np.zeros(len(Q)), np.zeros(len(Q)), np.zeros(len(Q))
    for t, q in enumerate(Q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        f = frames[t]
        err[t] = np.linalg.norm(data.xpos[b] - g0["x"][f], axis=-1).mean()
        ex = np.linalg.norm(data.xpos[b] - gp["x"][f], axis=-1)
        er = np.linalg.norm(log_so3(np.swapaxes(data.xmat[b].reshape(-1, 3, 3), -1, -2) @ gp["R"][f]), axis=-1)
        err_p[t], L_up[t] = ex.mean(), (upper.W_X * ex ** 2 + upper.W_R * er ** 2).sum()   # eq. 17, Tab. 2 weights
    contact = metrics.reference_contact(m["x"], m["fps"])[frames]
    strict = metrics.strict_contact(m["x"], m["fps"])[frames]
    res = metrics.table(*probe(model, data, Q), contact, 1 / DT, strict) if len(Q) >= 3 else \
        dict.fromkeys(("ground_time", "ground_cm", "self_time", "self_cm", "slide_cm_s", "float_cm", "contact_frac",
                       "slide_strict_cm_s", "float_strict_cm"), np.nan)
    return dict(fell=bool(z["fell"]), dur_s=len(Q) * DT, clip_s=float(z["clip_s"]), body_cm=err.mean() * 100,
                body_p_cm=err_p.mean() * 100 if len(Q) else np.nan, upper_L=L_up.mean() if len(Q) else np.nan,
                force_pct=np.abs(L[:, :3]).sum(1).mean() / (MASS * 9.81) * 100,
                torque_nm=np.linalg.norm(L[:, 3:6], axis=1).mean(), **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--clips", nargs="+", default=["07_01", "02_01", "05_02", "05_06", "60_01"])
    ap.add_argument("--out", default=str(WS / "Reactor/outputs/s4/isaac"))
    ap.add_argument("--params", action="append", default=[], metavar="NAME=p.npz",
                    help="learned p of method NAME, for rollouts that do not store it (before ADR 0012)")
    a = ap.parse_args()
    params = {k: load_params(v) for k, v in (s.split("=", 1) for s in a.params)}
    model, data = load()
    methods = sorted(p.name for p in Path(a.dir).iterdir() if p.is_dir())
    rows = []
    for clip in a.clips:
        m, _, g0, _, _ = build_reference(clip_path(clip), model, data)
        rows.append(dict(method="IK", clip=clip, **ik_metrics(clip, model, data, rate=1 / DT)))
        for name in methods:
            for tag, label in (("", name), ("_nowrench", name + " no-wrench")):
                f = Path(a.dir) / name / f"{clip}{tag}.npz"
                if f.exists():
                    r = isaac_metrics(f, clip, model, data, g0, m, params.get(name))
                    rows.append(dict(method=label, clip=clip, **r))
                    print(f"{label:16s} {clip}: {'fell' if r['fell'] else 'ok  '} {r['dur_s']:5.1f}/{r['clip_s']:.1f} s, "
                          f"body {r['body_cm']:5.1f} cm (vs g(p) {r['body_p_cm']:.1f}, L {r['upper_L']:.2f}), force {r['force_pct']:4.1f} %, torque {r['torque_nm']:5.1f} Nm",
                          flush=True)
    for r in rows:
        r["survived"] = 100 * r["dur_s"] / r["clip_s"]
        r["ground_time"], r["self_time"] = 100 * r["ground_time"], 100 * r["self_time"]
    write(rows, Path(a.out))


if __name__ == "__main__":
    main()
