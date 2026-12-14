"""IK clips -> one AMP motion file (AMP ADR 0001). CPU only (MuJoCo on the pinned G1 MJCF).

Data source: the kinematic IK clips (per-frame IK, p = 0, no learning) in Reactor/outputs/s1b_ik/<clip>/ik.npz:
qpos (T, 36) = root pos 3 + quat wxyz 4 + 29 joints (MuJoCo order), fps 120. They are the common starting point of
ReActor and AMP. Step 1 copies them ONCE into AMP/outputs/motions/raw/ (frozen; a later change of the ReActor file
only gives a warning, --refresh re-copies on purpose). Everything after reads only the frozen copy.

Step 2 resamples to the policy rate (50 Hz: root and joints linear, root quaternion slerp), differentiates
(central differences, mj_differentiatePos), runs forward kinematics for the end effectors and computes the
discriminator features with AMP/core/features.py (the same function the env uses).

  python -m AMP.data.export [--clips 02_01 07_01] [--name walk] [--refresh]
Output: AMP/outputs/motions/<name>.npz (+ raw/ frozen copies); hashes of the copies in AMP/data/motion_manifest.json.
"""
import argparse
import hashlib
import json
import shutil
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np
import torch

from AMP.core.features import EE_BODIES, state_features
from AMP.third_party.pin import HERE as TP, WS

OUT = WS / "AMP/outputs/motions"
MANIFEST = WS / "AMP/data/motion_manifest.json"     # tracked by git (outputs/ and *.npz are ignored)
SRC = "Reactor/outputs/s1b_ik/{clip}/ik.npz"
SCENE = TP / "g1/scene.xml"
DT = 0.02                                       # policy step: 4 x 5 ms
CLIPS = ["02_01", "07_01"]                      # AMP ADR 0001: the two walking clips


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_model():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    return m, mujoco.MjData(m)


def freeze(clips, out=OUT, ws=WS, refresh=False, mf=None):
    """Copy the IK clips into out/raw/ once. -> {clip: frozen path}; manifest records source path and hashes."""
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    mf = Path(mf) if mf else (MANIFEST if out == OUT else out / "manifest.json")
    man = json.loads(mf.read_text()) if mf.exists() else {}
    paths = {}
    for c in clips:
        src, dst = ws / SRC.format(clip=c), raw / f"{c}.npz"
        if refresh or not dst.exists():
            shutil.copyfile(src, dst)
            man[c] = dict(source=SRC.format(clip=c), sha256=sha(dst), copied=time.strftime("%Y-%m-%d %H:%M:%S"))
        elif src.exists() and sha(src) != man.get(c, {}).get("sha256"):
            warnings.warn(f"{src} changed since it was frozen; AMP keeps using {dst} (--refresh to re-copy)")
        paths[c] = dst
    mf.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return paths


def slerp(q0, q1, a):
    """Batched quaternion slerp (wxyz), a (N,)."""
    d = (q0 * q1).sum(-1)
    q1 = np.where(d[:, None] < 0, -q1, q1)
    d = np.abs(d).clip(max=1.0)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-6
    w0 = np.where(small, 1 - a, np.sin((1 - a) * th) / np.where(small, 1, s))
    w1 = np.where(small, a, np.sin(a * th) / np.where(small, 1, s))
    q = w0[:, None] * q0 + w1[:, None] * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def resample(Q, fps, dt=DT):
    """qpos (T,36) at fps -> qpos at 1/dt over the same time span."""
    t = np.arange(0.0, (len(Q) - 1) / fps + 1e-9, dt)
    u = t * fps
    i0 = np.minimum(np.floor(u).astype(int), len(Q) - 2)
    a = u - i0
    out = (1 - a)[:, None] * Q[i0] + a[:, None] * Q[i0 + 1]
    out[:, 3:7] = slerp(Q[i0, 3:7], Q[i0 + 1, 3:7], a)
    return out


def velocities(model, Q, dt=DT):
    """Central differences -> (T, 35): world linear velocity 3, WORLD angular velocity 3, joint velocities 29."""
    T, nv = len(Q), model.nv
    V = np.zeros((T, nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(model, V[t], (b - a) * dt, Q[a], Q[b])
    R = np.zeros((T, 9))
    for t in range(T):
        mujoco.mju_quat2Mat(R[t], Q[t, 3:7])
    V[:, 3:6] = np.einsum("tij,tj->ti", R.reshape(-1, 3, 3), V[:, 3:6])   # MuJoCo free-joint w is in the body frame
    return V, R.reshape(-1, 3, 3)


def end_effectors(model, data, Q):
    ids = [model.body(n).id for n in EE_BODIES]
    E = np.zeros((len(Q), len(ids), 3))
    for t, q in enumerate(Q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        E[t] = data.xpos[ids]
    return E


def clip_motion(model, data, Q, fps, dt=DT):
    Q = resample(Q, fps, dt)
    V, R = velocities(model, Q, dt)
    E = end_effectors(model, data, Q)
    f = lambda x: torch.as_tensor(x, dtype=torch.float64)
    feat = state_features(f(Q[:, :3]), f(R), f(V[:, :3]), f(V[:, 3:6]), f(Q[:, 7:]), f(V[:, 6:]), f(E)).numpy()
    return dict(qpos=Q, qvel=V, ee=E, feat=feat)


def export(clips=CLIPS, name="walk", out=OUT, ws=WS, refresh=False):
    model, data = load_model()
    raw = freeze(clips, out, ws, refresh)
    parts = []
    for c in clips:
        z = np.load(raw[c])
        parts.append(clip_motion(model, data, z["qpos"], float(z["fps"])))
    cat = {k: np.concatenate([p[k] for p in parts]).astype(np.float32) for k in parts[0]}
    lens = np.array([len(p["qpos"]) for p in parts])
    joints = [model.joint(j).name for j in range(1, model.njnt)]
    path = out / f"{name}.npz"
    np.savez(path, **cat, dt=DT, clips=np.array(clips), clip_len=lens, clip_start=np.r_[0, np.cumsum(lens)[:-1]],
             joint_names=np.array(joints), ee_names=np.array(EE_BODIES),
             raw_sha256=np.array([sha(raw[c]) for c in clips]))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=CLIPS)
    ap.add_argument("--name", default="walk")
    ap.add_argument("--refresh", action="store_true", help="re-copy the IK clips from Reactor/outputs (on purpose)")
    a = ap.parse_args()
    p = export(a.clips, a.name, refresh=a.refresh)
    z = np.load(p)
    print(f"{p}: {len(z['feat'])} frames @ {1 / float(z['dt']):.0f} Hz, clips {list(z['clips'])} {list(z['clip_len'])}, "
          f"features {z['feat'].shape[1]}")
