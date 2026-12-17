"""Discriminator-independent closeness of policy motion to the reference walks (CPU, saved rollouts only).

  CUDA_VISIBLE_DEVICES= python -m AMP_hw.style_distance > AMP_hw/outputs/style_distance.md

a) nearest-neighbour distance of every policy transition (s, s') to the reference transitions, in reference-
   standardized feature space (overall, RMS per dimension, and per feature group with its own nearest neighbour).
   Floors: reference vs itself with a +-10-frame exclusion window, cross-clip (02_01 vs 07_01), and three held-out IK
   walks (05_02, 05_06, 60_01; read-only from the shared IK output, never used in training).
b) gait and pose: arm joint angles, step frequency, stride length, double support, swing clearance, from world foot
   (ankle_roll body) heights; contact = foot z below that foot's 5th percentile + 2 cm in that sequence.
c) cross-judge: every run's final discriminator (own normalizer) scores every run's transitions and the reference.
"""
from pathlib import Path

import mujoco
import numpy as np
import torch

from AMP.core.discriminator import Discriminator
from AMP.core.features import DIM, EE_BODIES, quat_wxyz_to_mat, state_features
from AMP.data import export as ex
from AMP.diagnose import GROUPS, HELD_OUT, pairs
from AMP.third_party.pin import WS

RUNS = {  # name: (rollout dir, discriminator loader)
    "pilot 1": (WS / "AMP/outputs/eval/pilot_seed1/rollouts", ("ours", WS / "AMP/outputs/runs/pilot_seed1/disc_latest.pt")),
    "pilot2_code": (WS / "AMP/outputs/eval/pilot2_code/rollouts", ("ours", WS / "AMP/outputs/runs/pilot2_code/disc_latest.pt")),
    "pilot3_dlr1e-5": (WS / "AMP/outputs/eval/pilot3_dlr1e-5/rollouts", ("ours", WS / "AMP/outputs/runs/pilot3_dlr1e-5/disc_latest.pt")),
    "hw_g1_seed1": (WS / "AMP_hw/outputs/eval/hw_g1_seed1/rollouts", ("theirs", WS / "AMP_hw/outputs/runs/hw_g1_seed1/model_2000.pt")),
}
ARMS = ["shoulder_pitch", "shoulder_roll", "elbow"]


def world_ee(model, data, Q):
    ids = [model.body(n).id for n in EE_BODIES]
    E = np.zeros((len(Q), len(ids), 3))
    for t, q in enumerate(Q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        E[t] = data.xpos[ids]
    return E


def rollout(model, data, f):
    z = np.load(f)
    Q = z["qpos"]
    E = world_ee(model, data, Q)
    T = lambda x: torch.as_tensor(x, dtype=torch.float64)
    R = quat_wxyz_to_mat(T(Q[:, 3:7]))
    v_w = (R @ T(z["v_b"])[..., None])[..., 0]
    w_w = (R @ T(z["w_b"])[..., None])[..., 0]
    feat = state_features(T(Q[:, :3]), R, v_w, w_w, T(Q[:, 7:]), T(z["qd"]), T(E)).numpy()
    return dict(Q=Q, E=E, feat=feat, vx=float(z["cmd"][0, 0]), dt=float(z["dt"]), v_b=z["v_b"])


def nn_dist(X, Y, exclude=None):
    """Min Euclidean distance from rows of X to rows of Y (torch cdist); exclude[i] = (lo, hi) index window of Y."""
    d = torch.cdist(torch.as_tensor(X), torch.as_tensor(Y))
    if exclude is not None:
        for i, (lo, hi) in enumerate(exclude):
            d[i, lo:hi] = np.inf
    return d.min(1).values.numpy()


def pair_slices():
    """Feature groups on the (s, s') pair: the group in s and in s'."""
    return {g: np.r_[np.arange(s.start, s.stop), DIM + np.arange(s.start, s.stop)] for g, s in GROUPS.items()}


def gait(Q, E, dt):
    """-> dict of gait numbers for one sequence (feet = EE 2, 3)."""
    z = E[:, 2:, 2]
    contact = z < (np.percentile(z, 5, axis=0) + 0.02)
    out = dict(double_support=float((contact[:, 0] & contact[:, 1]).mean()))
    td = [np.flatnonzero(np.diff(contact[:, k].astype(int)) == 1) + 1 for k in range(2)]
    n_steps = sum(len(t) for t in td)
    out["step_freq"] = n_steps / (len(Q) * dt)
    strides = [np.linalg.norm(E[t[1:], 2 + k, :2] - E[t[:-1], 2 + k, :2], axis=1) for k, t in enumerate(td)]
    strides = np.concatenate(strides) if any(len(s) for s in strides) else np.array([])
    out["stride"] = float(strides.mean()) if len(strides) else float("nan")
    clear = []
    for k in range(2):
        sw = ~contact[:, k]
        base = np.percentile(z[:, k], 5)
        edges = np.flatnonzero(np.diff(np.r_[0, sw.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 3:
                clear.append(z[a:b, k].max() - base)
    out["clearance"] = float(np.mean(clear)) if clear else float("nan")
    out["speed"] = float(np.linalg.norm(Q[-1, :2] - Q[0, :2]) / (len(Q) * dt))
    return out


def judges():
    import AMP_hw.g1.runner  # noqa: F401  (registers the loader before their package is used)
    from AMP_hw.amp_rsl_rl.algorithms.amp_discriminator import AMPDiscriminator
    out = {}
    for name, (_, (kind, path)) in RUNS.items():
        if kind == "ours":
            sd = torch.load(path, map_location="cpu")
            act = "relu" if False else "elu"
            d = Discriminator(2 * DIM, activation=act)
            d.load_state_dict(sd)
            d.eval()
            out[name] = lambda x, d=d: d(torch.as_tensor(x, dtype=torch.float32))
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            d = AMPDiscriminator(2 * DIM, 2.0, [1024, 512], "cpu", 0.3)
            d.load_state_dict(ck["discriminator_state_dict"])
            d.eval()
            nz = ck["amp_normalizer"]

            def f(x, d=d, nz=nz):
                x = torch.as_tensor(x, dtype=torch.float32)
                s, s2 = nz.normalize_torch(x[:, :DIM], "cpu"), nz.normalize_torch(x[:, DIM:], "cpu")
                return d(torch.cat([s, s2], -1)).squeeze(-1)
            out[name] = f
    return out


def main():
    torch.set_grad_enabled(False)
    model, data = ex.load_model()
    z = np.load(WS / "AMP/outputs/motions/walk.npz")
    feat, st, ln = z["feat"].astype(np.float64), z["clip_start"], z["clip_len"]
    ref = pairs(feat, st, ln)
    idx = np.concatenate([np.arange(s, s + n - 1) for s, n in zip(st, ln)])
    clip_of = np.concatenate([np.full(n - 1, i) for i, n in enumerate(ln)])
    mu, sd = ref.mean(0), np.maximum(ref.std(0), 1e-3)
    S = lambda X: (X - mu) / sd
    refz = S(ref)
    G = pair_slices()

    # --- floors
    floors = {}
    win = [(max(0, j - 10), j + 11) for j in range(len(ref))]
    floors["ref vs ref (±10 frames excluded)"] = refz
    floor_d = {"ref vs ref (±10 frames excluded)": (refz, win)}
    for c in (0, 1):
        floor_d[f"ref clip {z['clips'][c]} vs other clip"] = (refz[clip_of == c], None, refz[clip_of != c])
    held = []
    for c in HELD_OUT:
        q = np.load(WS / ex.SRC.format(clip=c))
        m = ex.clip_motion(model, data, q["qpos"], float(q["fps"]))
        held.append(pairs(m["feat"], [0], [len(m["feat"])]))
    floor_d["held-out IK walks (05_02, 05_06, 60_01)"] = (S(np.concatenate(held)), None)

    # --- runs
    R = {}
    for name, (rd, _) in RUNS.items():
        R[name] = [rollout(model, data, f) for f in sorted(Path(rd).glob("*.npz"))]

    def dist_rows(X, exclude=None, Y=None):
        Y = refz if Y is None else Y
        row = {"all": nn_dist(X, Y, exclude)}
        for g, ix in G.items():
            row[g] = nn_dist(X[:, ix], Y[:, ix], exclude)
        return row

    print("## a) nearest-neighbour distance to the reference transitions (standardized; mean / median; "
          "'all' = RMS per dimension, divided by sqrt(160))\n")
    hdr = ["all"] + list(G)
    print("| set | n | " + " | ".join(hdr) + " |\n|---|---|" + "---|" * len(hdr))

    def show(label, row, n):
        cells = []
        for k in hdr:
            dim = 2 * DIM if k == "all" else len(G[k])
            v = row[k] / np.sqrt(dim)
            cells.append(f"{v.mean():.2f} / {np.median(v):.2f}")
        print(f"| {label} | {n} | " + " | ".join(cells) + " |")

    for label, spec in floor_d.items():
        X, exc = spec[0], spec[1]
        Y = spec[2] if len(spec) > 2 else None
        show(label, dist_rows(X, exc, Y), len(X))
    summary = {}
    for name, rolls in R.items():
        for vx in (None, 0.4, 0.8, 1.2):
            sel = [r for r in rolls if vx is None or abs(r["vx"] - vx) < 1e-3]
            X = S(np.concatenate([pairs(r["feat"], [0], [len(r["feat"])]) for r in sel]))
            row = dist_rows(X)
            if vx is None:
                summary[name] = row
            show(f"{name}" + ("" if vx is None else f", v_x {vx}"), row, len(X))

    # --- gait
    names = [str(n) for n in z["joint_names"]]
    arm_ix = {a: [names.index(f"{s}_{a}_joint") for s in ("left", "right")] for a in ARMS}
    print("\n## b) gait and pose (mean over sequences; arm angles in rad, mean of left/right with the right side's roll "
          "sign flipped)\n")
    cols = ["speed", "step_freq", "stride", "double_support", "clearance"] + ARMS
    print("| set | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))

    def arm_stats(Q):
        q = Q[:, 7:]
        o = {}
        for a, (l, r) in arm_ix.items():
            sgn = -1 if a == "shoulder_roll" else 1
            o[a] = float(np.mean(np.r_[q[:, l], sgn * q[:, r]]))
        return o

    def row_of(seqs):
        rows = [gait(Q, E, dt) | arm_stats(Q) for Q, E, dt in seqs]
        return {k: np.nanmean([r[k] for r in rows]) for k in cols}

    Qr = z["qpos"]
    Er = world_ee(model, data, Qr)
    ref_seqs = [(Qr[s:s + n], Er[s:s + n], float(z["dt"])) for s, n in zip(st, ln)]
    for i, sq in enumerate(ref_seqs):
        r = row_of([sq])
        print(f"| reference {z['clips'][i]} | " + " | ".join(f"{r[k]:.2f}" for k in cols) + " |")
    for name, rolls in R.items():
        for vx in (0.4, 0.8, 1.2):
            r = row_of([(x["Q"], x["E"], x["dt"]) for x in rolls if abs(x["vx"] - vx) < 1e-3])
            print(f"| {name}, v_x {vx} | " + " | ".join(f"{r[k]:.2f}" for k in cols) + " |")

    # --- cross-judge
    J = judges()
    print("\n## c) cross-judge: mean D (implied r_s) of each run's final discriminator (columns) on each set (rows)\n")
    print("| set | " + " | ".join(f"D of {j}" for j in J) + " |\n|---|" + "---|" * len(J))
    sets = {"reference (train)": ref, "held-out IK walks": np.concatenate(held)}
    for name, rolls in R.items():
        sets[name] = np.concatenate([pairs(r["feat"], [0], [len(r["feat"])]) for r in rolls])
    for sname, X in sets.items():
        cells = []
        for jn, f in J.items():
            d = f(X)
            rs = torch.clamp(1 - 0.25 * (d - 1) ** 2, min=0)
            cells.append(f"{d.mean():+.2f} ({rs.mean():.2f})")
        print(f"| {sname} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
