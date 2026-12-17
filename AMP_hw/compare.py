"""One table and one overlaid curves PNG for our AMP runs (AMP/outputs/runs/<run>) and port runs
(AMP_hw/outputs/runs/<run>), on common quantities (CPU).

  python -m AMP_hw.compare --ours pilot_seed1 pilot2_code --port hw_g1_seed1 --png AMP_hw/outputs/compare.png

Mapping (ours <- rsl_rl 6.1 + AMP/train.py tags; port <- the authors' runner tags + AMP_hw/g1/style_log.py + its
stdout log for D predictions, which their runner prints but does not write to TensorBoard):
  r_g        /amp/r_task                         | Episode//task/r_g       (pilot 1: abs form; others: squared)
  r_s        /amp/r_style                        | AMP_hw/r_style          (both in [0, 1], before any coefficient)
  ep. length Training/mean_episode_length        | Train/mean_episode_length
  D MSE      0.5 (AMP/loss_ref + AMP/loss_pol)   | Loss/AMP                (both 0.5 (MSE_ref + MSE_pol), no GP)
  D(ref)     AMP/d_ref                           | "AMP mean expert pred" (train.log)
  D(pi)      AMP/d_pol                           | "AMP mean policy pred" (train.log)
  lr         Optimizer/learning_rate             | Loss/learning_rate      (port: shared by policy and D)
  noise rad  Model/mean_policy_std x 0.5         | Policy/mean_noise_std x 0.25   (std on the joint targets)
  err v, w   /task/err_v_xy, /task/err_w_z       | Episode//task/err_v_xy, Episode//task/err_w_z
"""
import argparse
import re
from pathlib import Path

import numpy as np

from AMP.viz import scalars

WS = Path(__file__).resolve().parents[1]
ROWS = ["r_g", "r_s", "ep_len", "d_mse", "d_ref", "d_pol", "lr", "noise_rad", "err_v", "err_w"]
TITLES = dict(r_g="task reward r_g (step mean)", r_s="style reward r_s (step mean, [0,1])",
              ep_len="episode length [steps]", d_mse="D loss 0.5(MSE_ref+MSE_pol)", d_ref="D(reference)",
              d_pol="D(policy)", lr="learning rate", noise_rad="action noise on targets [rad]",
              err_v="|v*_xy - v_xy| [m/s]", err_w="|w*_z - w_z| [rad/s]")


def ours(run):
    s = scalars(WS / "AMP/outputs/runs" / run)
    g = lambda t: s[t]
    lr, lp = g("AMP/loss_ref"), g("AMP/loss_pol")
    std = g("Model/mean_policy_std")
    return dict(r_g=g("/amp/r_task"), r_s=g("/amp/r_style"), ep_len=g("Training/mean_episode_length"),
                d_mse=(lr[0], 0.5 * (lr[1] + lp[1])), d_ref=g("AMP/d_ref"), d_pol=g("AMP/d_pol"),
                lr=g("Optimizer/learning_rate"), noise_rad=(std[0], 0.5 * std[1]),
                err_v=g("/task/err_v_xy"), err_w=g("/task/err_w_z"))


def port(run, log=None):
    d = WS / "AMP_hw/outputs/runs" / run
    s = scalars(d)
    g = lambda t: s[t]
    std = g("Policy/mean_noise_std")
    out = dict(r_g=g("Episode//task/r_g"), r_s=g("AMP_hw/r_style"), ep_len=g("Train/mean_episode_length"),
               d_mse=g("Loss/AMP"), lr=g("Loss/learning_rate"), noise_rad=(std[0], 0.25 * std[1]),
               err_v=g("Episode//task/err_v_xy"), err_w=g("Episode//task/err_w_z"))
    log = Path(log) if log else WS / "AMP_hw/outputs" / run / "train.log"
    if log.exists():
        txt = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text())
        its = [int(m) for m in re.findall(r"Learning iteration (\d+)/", txt)]
        pol = [float(m) for m in re.findall(r"AMP mean policy pred:\s*([-\d.eE+]+)", txt)]
        exp = [float(m) for m in re.findall(r"AMP mean expert pred:\s*([-\d.eE+]+)", txt)]
        n = min(len(its), len(pol), len(exp))
        out["d_pol"] = (np.array(its[:n]), np.array(pol[:n]))
        out["d_ref"] = (np.array(its[:n]), np.array(exp[:n]))
    return out


def at(series, it, w=10):
    x, y = series
    m = (x >= it - w) & (x <= it + w)
    return float(np.mean(y[m])) if m.any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--port", nargs="*", default=[])
    ap.add_argument("--its", type=int, nargs="+", default=[0, 250, 500, 1000, 1500, 1990])
    ap.add_argument("--png")
    a = ap.parse_args()
    runs = {f"{r} (ours)": ours(r) for r in a.ours} | {f"{r} (authors' alg.)": port(r) for r in a.port}
    for name, s in runs.items():
        print(f"\n### {name}\n| quantity | " + " | ".join(f"it {i}" for i in a.its) + " |")
        print("|---" * (len(a.its) + 1) + "|")
        for k in ROWS:
            if k in s:
                print(f"| {k} | " + " | ".join(f"{at(s[k], i):.3g}" for i in a.its) + " |")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 5, figsize=(20, 7), constrained_layout=True)
        for ax, k in zip(axs.flat, ROWS):
            for name, s in runs.items():
                if k in s:
                    ax.plot(*s[k], lw=1, label=name)
            if k == "lr":
                ax.set_yscale("log")
            ax.set_title(TITLES[k], fontsize=10)
            ax.set_xlabel("iteration", fontsize=8)
            ax.grid(alpha=0.3)
        axs.flat[0].legend(frameon=False, fontsize=8)
        Path(a.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.png, dpi=120)
        print(f"\n-> {a.png}")


if __name__ == "__main__":
    main()
