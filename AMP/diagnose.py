"""CPU diagnostics for a trained AMP run: why does D separate reference and policy? (devlog 2026-12-15-pilot-diagnosis)

  CUDA_VISIBLE_DEVICES= python -m AMP.diagnose AMP/outputs/runs/pilot_seed1 AMP/outputs/eval/pilot_seed1/rollouts

a) memorization: D on held-out IK clips (05_02, 05_06, 60_01; read-only from the shared IK source, p = 0, never
   used for training) and on perturbed reference pairs (Gaussian noise at 1/5/20 % of each feature's std, time-reversed)
b) feature mismatch: per feature group, reference vs policy rollout states (mean, std, best single-feature AUC,
   held-out accuracy of a linear classifier on that group alone)
c) heights: pelvis and foot (ankle_roll body) heights in the reference vs the rollouts vs the MJCF stand pose
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from AMP.core.discriminator import Discriminator
from AMP.core.features import DIM, EE_BODIES, quat_wxyz_to_mat, state_features
from AMP.data import export as ex
from AMP.third_party.pin import WS

GROUPS = {"joint pos": slice(0, 29), "joint vel": slice(29, 58), "base lin vel": slice(58, 61),
          "base ang vel": slice(61, 64), "end-effector pos": slice(64, 76), "base height": slice(76, 77),
          "projected gravity": slice(77, 80)}
HELD_OUT = ["05_02", "05_06", "60_01"]
ITS = [100, 200, 300, 500, 1000, "latest"]


def pairs(feat, starts, lens):
    idx = np.concatenate([np.arange(s, s + n - 1) for s, n in zip(starts, lens)])
    return np.concatenate([feat[idx], feat[idx + 1]], 1)


def rollout_features(model, data, files):
    """Rollout npz (qpos MuJoCo order, v_b, w_b, qd) -> state features (T, 80) per file, same function as training."""
    ids = [model.body(n).id for n in EE_BODIES]
    out = []
    for f in files:
        z = np.load(f)
        Q = z["qpos"]
        E = np.zeros((len(Q), 4, 3))
        for t, q in enumerate(Q):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            E[t] = data.xpos[ids]
        T = lambda x: torch.as_tensor(x, dtype=torch.float64)
        R = quat_wxyz_to_mat(T(Q[:, 3:7]))
        v_w = (R @ T(z["v_b"])[..., None])[..., 0]
        w_w = (R @ T(z["w_b"])[..., None])[..., 0]
        out.append(state_features(T(Q[:, :3]), R, v_w, w_w, T(Q[:, 7:]), T(z["qd"]), T(E)).numpy())
    return out


def auc(a, b):
    """P(score_a > score_b), via ranks; symmetric version max(auc, 1 - auc)."""
    x = np.concatenate([a, b])
    r = np.argsort(np.argsort(x)) + 1
    u = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2
    v = u / (len(a) * len(b))
    return max(v, 1 - v)


def linear_acc(a, b, seed=0):
    """Held-out accuracy of a logistic regression a vs b (50/50 split), features standardized on the train half."""
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(np.concatenate([a, b]), dtype=torch.float32)
    y = torch.cat([torch.ones(len(a)), torch.zeros(len(b))])
    p = torch.randperm(len(X), generator=g)
    tr, te = p[: len(p) // 2], p[len(p) // 2:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True)
    b0 = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b0], lr=0.05)
    wt = torch.where(y[tr] > 0, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean()))   # balance the classes
    for _ in range(300):
        loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(X[tr] @ w + b0, y[tr], reduction="none")).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    pred = (X[te] @ w + b0 > 0).float()
    yt = y[te]
    return 0.5 * ((pred[yt > 0] == 1).float().mean() + (pred[yt == 0] == 0).float().mean()).item()   # balanced acc


def main(run_dir, rollout_dir):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    run_dir, rollout_dir = Path(run_dir), Path(rollout_dir)
    model, data = ex.load_model()
    z = np.load(WS / "AMP/outputs/motions/walk.npz")
    ref_s = z["feat"].astype(np.float64)
    ref = pairs(ref_s, z["clip_start"], z["clip_len"])
    held = {}
    for c in HELD_OUT:
        q = np.load(WS / ex.SRC.format(clip=c))
        m = ex.clip_motion(model, data, q["qpos"], float(q["fps"]))
        held[c] = pairs(m["feat"], [0], [len(m["feat"])])
    pol_list = rollout_features(model, data, sorted(rollout_dir.glob("*.npz")))
    pol_s = np.concatenate(pol_list)
    pol = np.concatenate([pairs(f, [0], [len(f)]) for f in pol_list])
    early = np.concatenate([np.concatenate([f[:5], f[1:6]], 1) for f in pol_list])   # first 5 pairs after RSI
    sd = ref.std(0) + 1e-8
    sets = {"reference (train)": ref, **{f"held-out {c}": h for c, h in held.items()}}
    for k in (0.01, 0.05, 0.2):
        sets[f"ref + noise {int(k * 100)}% std"] = ref + rng.normal(size=ref.shape) * sd * k
    sets["ref time-reversed (s', s)"] = np.concatenate([ref[:, DIM:], ref[:, :DIM]], 1)
    sets["policy rollouts (it 1999)"] = pol
    sets["policy, first 5 steps after RSI"] = early

    print("## a) D score (mean; +1 = reference, -1 = policy) and style reward r_s")
    print("| set | n | " + " | ".join(f"D it {i}" for i in ITS) + " |")
    print("|---|---|" + "---|" * len(ITS))
    discs = {}
    for i in ITS:
        d = Discriminator(2 * DIM)
        d.load_state_dict(torch.load(run_dir / f"disc_{i}.pt", map_location="cpu"))
        discs[i] = d.eval()
    for name, X in sets.items():
        x = torch.as_tensor(X, dtype=torch.float32)
        cells = []
        with torch.no_grad():
            for i in ITS:
                dv = discs[i](x)
                cells.append(f"{dv.mean():+.2f} (r_s {discs[i].style_reward(x).mean():.2f})")
        print(f"| {name} | {len(X)} | " + " | ".join(cells) + " |")

    print("\n## b) feature groups: reference states vs policy rollout states (it 1999)")
    print("| group | ref mean | pol mean | ref std | pol std | best 1-feature AUC | linear acc (group only) |")
    print("|---|---|---|---|---|---|---|")
    for g, s in GROUPS.items():
        a, b = ref_s[:, s], pol_s[:, s]
        best = max(auc(a[:, j], b[:, j]) for j in range(a.shape[1]))
        acc = linear_acc(a, b)
        fm = lambda v: np.array2string(v, precision=2, max_line_width=200) if v.size <= 3 else f"|.| {np.abs(v).mean():.2f}"
        print(f"| {g} | {fm(a.mean(0))} | {fm(b.mean(0))} | {fm(a.std(0))} | {fm(b.std(0))} | {best:.3f} | {acc:.3f} |")
    print(f"| all 80 | | | | | | {linear_acc(ref_s, pol_s):.3f} |")
    print(f"| all except height + gravity | | | | | | {linear_acc(ref_s[:, :76], pol_s[:, :76]):.3f} |")

    print("\n## c) heights [m]")
    stand = model.key("stand").qpos.copy()
    data.qpos[:] = stand
    mujoco.mj_kinematics(model, data)
    feet = [model.body(n).id for n in EE_BODIES[2:]]
    print(f"MJCF stand pose: pelvis {stand[2]:.3f}, ankle_roll bodies z {data.xpos[feet, 2].round(3)}")
    for name, Q in [("reference 02_01+07_01", z["qpos"]), ("policy rollouts", np.concatenate([np.load(f)["qpos"] for f in sorted(rollout_dir.glob('*.npz'))]))]:
        fz = []
        for q in Q:
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            fz.append(data.xpos[feet, 2].min())
        fz = np.array(fz)
        pz = Q[:, 2]
        print(f"{name}: pelvis z p5/p50/p95 {np.percentile(pz, [5, 50, 95]).round(3)}, "
              f"lower ankle_roll z p5/p50/p95 {np.percentile(fz, [5, 50, 95]).round(3)}")
    print(f"reference joint vel |qd| p50/p99 {np.percentile(np.abs(ref_s[:, 29:58]), [50, 99]).round(2)}, "
          f"policy {np.percentile(np.abs(pol_s[:, 29:58]), [50, 99]).round(2)} rad/s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
