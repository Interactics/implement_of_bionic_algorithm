"""S4 (paper Tab. 3): IK baseline vs trained policies on all clips, one table + one figure.

  .venv/bin/python -m Reactor.sim.mujoco.s4_compare \
      --method S2=Reactor/outputs/s2_tracking/is_s2/model_19999.pt \
      --method S3=Reactor/outputs/s2_tracking/is_s3/model_19999.pt:Reactor/outputs/s2_tracking/is_s3/p_19950.npz \
      [--clips 07_01 02_01 05_02 05_06 60_01] [--no-wrench] [--gif] [--out Reactor/outputs/s4/final]

Each policy runs from frame 0 to the end of each clip (MuJoCo, deterministic). --no-wrench adds a second row per
policy with the helper root wrench forced to 0: the physically honest number. Checkpoints from the Isaac Lab runs work
unchanged (same observation/action layout, ADR 0009). Writes table.md, results.csv and s4.png into --out.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Reactor.core.motion import WS
from Reactor.sim.mujoco.eval_tracking import evaluate, ik_metrics, load_params
from Reactor.sim.mujoco.g1 import load

COLS = [("survived", "survived [%]"), ("body_cm", "body err vs g(0) [cm]"), ("body_p_cm", "body err vs g(p) [cm]"),
        ("upper_L", "upper loss L"), ("slide_strict_cm_s", "slide, flat-foot contact [cm/s]"),
        ("float_strict_cm", "float, flat-foot contact [cm]"), ("force_pct", "root force [% weight]"), ("torque_nm", "root torque [Nm]"),
        ("slide_cm_s", "foot slide [cm/s]"), ("float_cm", "float [cm]"), ("ground_time", "floor pen. [% frames]"),
        ("self_time", "self pen. [% frames]"), ("self_cm", "self pen. depth [cm]")]


def run(methods, clips, no_wrench, gif):
    rows = []
    model, data = load()
    for clip in clips:
        rows.append(dict(method="IK", clip=clip, **ik_metrics(clip, model, data, rate=50.0)))   # policies run at 50 Hz
        for name, ckpt, params in methods:
            for nw in ([False, True] if no_wrench else [False]):
                r, _ = evaluate(ckpt, clip, load_params(params), nw, gif, "_nowrench" if nw else "")
                rows.append(dict(method=name + (" no-wrench" if nw else ""), clip=clip, **r))
                print(f"{rows[-1]['method']:14s} {clip}: {'fell' if r['fell'] else 'ok  '} {r['dur_s']:5.1f}/"
                      f"{r['clip_s']:.1f} s, body {r['body_cm']:5.1f} cm, force {r['force_pct']:4.1f} %", flush=True)
    for r in rows:
        r["survived"] = 100 * r["dur_s"] / r["clip_s"]
        r["ground_time"], r["self_time"] = 100 * r["ground_time"], 100 * r["self_time"]
    return rows


def write(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    keys = ["method", "clip"] + [k for k, _ in COLS] + ["dur_s", "clip_s", "fell", "ground_cm", "contact_frac"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = ["| method | clip | " + " | ".join(h for _, h in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for mth in methods:
        sub = [r for r in rows if r["method"] == mth]
        for r in sub:
            lines.append(f"| {mth} | {r['clip']} | " + " | ".join(f"{r[k]:.2f}" for k, _ in COLS) + " |")
        mean = {k: np.nanmean([r[k] for r in sub]) for k, _ in COLS}
        lines.append(f"| **{mth}** | **mean** | " + " | ".join(f"**{mean[k]:.2f}**" for k, _ in COLS) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n")

    clips = list(dict.fromkeys(r["clip"] for r in rows))
    shown = [c for c in COLS if c[0] in ("survived", "body_cm", "slide_cm_s", "self_time", "torque_nm", "force_pct")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    wdt = 0.8 / len(methods)
    for ax, (k, h) in zip(axes.flat, shown):
        for i, mth in enumerate(methods):
            v = [next((r[k] for r in rows if r["method"] == mth and r["clip"] == c), np.nan) for c in clips]
            ax.bar(np.arange(len(clips)) + (i - (len(methods) - 1) / 2) * wdt, v, wdt, label=mth)
        ax.set_title(h)
        ax.set_xticks(range(len(clips)), clips)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "s4.png", dpi=150)
    print("\n".join(lines))
    print(f"-> {out}/table.md, results.csv, s4.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", action="append", default=[], help="NAME=ckpt.pt[:p.npz]")
    ap.add_argument("--clips", nargs="+", default=["07_01", "02_01", "05_02", "05_06", "60_01"])
    ap.add_argument("--no-wrench", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--out", default=str(WS / "Reactor/outputs/s4/latest"))
    a = ap.parse_args()
    methods = []
    for s in a.method:
        name, rest = s.split("=", 1)
        ckpt, _, params = rest.partition(":")
        methods.append((name, ckpt, params or None))
    write(run(methods, a.clips, a.no_wrench, a.gif), Path(a.out))


if __name__ == "__main__":
    main()
