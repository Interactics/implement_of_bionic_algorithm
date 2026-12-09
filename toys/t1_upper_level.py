"""ReActor toy T1 (paper Sec. 4, eqs. 3-7): the upper level moves the reference so the robot can follow it.

One foot, one gait cycle, heights only (numpy, runs in seconds).

  source motion  m_t : mocap foot height. The stance phase is 2 cm BELOW the floor (a typical AMASS artifact).
  reference      g_t = m_t + p_z         (p_z = the paper's learnable vertical offset, Sec. 5)
  "policy"       phi_t: commanded foot height per frame (stands in for the RL policy's weights)
  "physics"      s_t = softplus(phi_t)   (the floor: the foot can't go below 0)
  lower level    max_phi  R = -mean((g - s)^2) - lam * mean(diff(phi)^2)    (track + smooth actions, like Tab. 1)
                 solved by noisy gradient ascent (noise = RL's sampled rollouts)
  upper level    min_p    L = mean((g - s*)^2)                              (the paper's loss l(g - s))

Four panels:
  A  L(p_z) by brute force: solve the lower level to convergence for every p_z    (Sec. 3, why nesting is costly)
  B  true gradient dL/dp_z (finite differences) vs the approximation (1 - alpha) * dl/dg * dg/dp   (eqs. 4-6)
  C  TTSA (one lower step, one p step, eqs. 3 + 7) vs "wait until RL converges, then one p step"
  D  reference and robot foot before / after

Usage:  python toys/t1_upper_level.py [--out outputs/toys/t1_upper_level.png]
"""
import argparse
from pathlib import Path

import numpy as np

T = 100                      # frames in one gait cycle (1 s at 100 Hz)
BETA = 400.0                 # floor sharpness of the softplus [1/m]
LAM = 1.0                    # action smoothness weight (like the paper's action-rate penalty)
LR = 0.08                    # lower-level step size ("PPO learning rate")
NOISE = 0.002                # gradient noise of one "rollout"
P_BOUND = 0.05               # projection set P: |p_z| <= 5 cm  (paper: delta_z = 0.5)

tau = np.arange(T) / T
STANCE = tau < 0.6
M = np.where(STANCE, -0.02, -0.02 + 0.07 * np.sin(np.pi * (tau - 0.6) / 0.4))  # source foot height [m]


def floor(phi):
    """softplus: s = log(1 + exp(beta phi)) / beta, and its slope ds/dphi."""
    x = BETA * phi
    s = np.where(x > 30, phi, np.log1p(np.exp(np.minimum(x, 30))) / BETA)
    return s, 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def lower_grad(phi, g):
    """dR/dphi for R = -mean((g - s)^2) - LAM * mean(diff(phi)^2) (scaled by T)."""
    s, ds = floor(phi)
    track = 2 * (g - s) * ds
    d = np.diff(phi)
    smooth = np.zeros(T)
    smooth[:-1] += 2 * d
    smooth[1:] -= 2 * d
    return track + LAM * smooth


def lower_step(phi, g, rng, noise=NOISE):
    return phi + LR * (lower_grad(phi, g) + rng.normal(0, noise, T))


def solve_lower(g, phi=None, steps=3000, rng=None):
    phi = np.maximum(g, 0) if phi is None else phi.copy()
    for _ in range(steps):
        phi = phi + LR * lower_grad(phi, g)  # noise-free: the exact optimum phi*(p)
    return phi


def upper_loss(g, s):
    return np.mean((g - s) ** 2)


def approx_grad(g, s, alpha):
    """Eq. (6)/(7): (1 - alpha) * dl/dg * dg/dp, with dl/dg = 2 (g - s) / T and dg/dp_z = 1."""
    return (1 - alpha) * np.mean(2 * (g - s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/toys/t1_upper_level.png")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    # --- A: brute force L(p_z) -------------------------------------------------------------------------------
    grid = np.linspace(-0.01, 0.04, 26)
    L, phis = [], []
    phi = None
    for p in grid:
        phi = solve_lower(M + p, phi)
        phis.append(phi)
        L.append(upper_loss(M + p, floor(phi)[0]))
    L = np.array(L)
    brute_steps = 3000 * len(grid)

    # --- B: true vs approximate gradient at the converged lower level ------------------------------------
    h = 1e-4
    true_g, approx = [], {0.0: [], 0.5: []}
    for p, phi in zip(grid, phis):
        lp = upper_loss(M + p + h, floor(solve_lower(M + p + h, phi, 1500))[0])
        lm = upper_loss(M + p - h, floor(solve_lower(M + p - h, phi, 1500))[0])
        true_g.append((lp - lm) / (2 * h))
        s = floor(phi)[0]
        for a in approx:
            approx[a].append(approx_grad(M + p, s, a))

    # --- C: TTSA vs nested -------------------------------------------------------------------------------------
    alpha, n_iter = 0.0, 4000
    eta_ttsa = 0.05                              # small: p is the slow timescale
    p, phi = 0.0, np.maximum(M, 0)
    ttsa_p, ttsa_L = [], []
    for _ in range(n_iter):
        phi = lower_step(phi, M + p, rng)        # one "PPO iteration" on the current reference
        s = floor(phi)[0]                        # rollout of the CURRENT policy (not the optimum)
        p = float(np.clip(p - eta_ttsa * approx_grad(M + p, s, alpha), -P_BOUND, P_BOUND))  # eq. (3)
        ttsa_p.append(p)
        ttsa_L.append(upper_loss(M + p, s))

    inner, eta_nested = 400, 0.05 * 20           # nested: converge first, then a 20x bigger p step
    p, phi = 0.0, np.maximum(M, 0)
    nest_p, nest_x = [0.0], [0]
    while nest_x[-1] < n_iter:
        for _ in range(inner):
            phi = lower_step(phi, M + p, rng)
        p = float(np.clip(p - eta_nested * approx_grad(M + p, floor(phi)[0], alpha), -P_BOUND, P_BOUND))
        nest_p.append(p)
        nest_x.append(nest_x[-1] + inner)

    s_before = floor(solve_lower(M))[0]
    p_final = ttsa_p[-1]
    s_after = floor(solve_lower(M + p_final))[0]

    # --- print + plot ------------------------------------------------------------------------------------------
    best = grid[np.argmax(L < 0.001 * L[0])]  # L is flat once the foot can follow: the smallest such p_z
    print(f"A brute force: smallest p_z with L=0: {100 * best:.2f} cm, cost {brute_steps} lower-level steps")
    reach = lambda xs, ps: next(x for x, q in zip(xs, ps) if q >= 0.95 * best)
    print(f"C TTSA:   p_z = {100 * p_final:.2f} cm after {n_iter} lower steps (one p update per step), "
          f"95 % of the way after {reach(range(1, n_iter + 1), ttsa_p)} steps")
    print(f"C nested: p_z = {100 * nest_p[-1]:.2f} cm after {nest_x[-1]} lower steps ({len(nest_p) - 1} p updates), "
          f"95 % of the way after {reach(nest_x, nest_p)} steps")
    print(f"D stance error before {1000 * np.abs(M + 0 - s_before)[STANCE].mean():.1f} mm, "
          f"after {1000 * np.abs(M + p_final - s_after)[STANCE].mean():.1f} mm")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    cm = 100 * grid

    a = ax[0, 0]
    a.plot(cm, 1e4 * L, "k.-")
    a.axvspan(100 * best, cm[-1], color="C2", alpha=0.15, label="L = 0: robot can follow")
    a.legend(fontsize=8)
    a.set(title=f"A  Brute force: L(p_z), lower level solved {len(grid)}x", xlabel="p_z [cm]", ylabel="L [cm²]")

    a = ax[0, 1]
    a.plot(cm, true_g, "k-", lw=2.5, label="true dL/dp (finite diff., re-solve RL)")
    a.plot(cm, approx[0.0], "C0--", label=r"approx, $\alpha=0$")
    a.plot(cm, approx[0.5], "C1--", label=r"approx, $\alpha=0.5$")
    a.axhline(0, c="gray", lw=0.5)
    a.set(title="B  Gradient: true vs eq. (6)", xlabel="p_z [cm]", ylabel="dL/dp_z")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(100 * np.array(ttsa_p), "C0", label="TTSA: p step after every lower step")
    a.step(nest_x, 100 * np.array(nest_p), "C3", where="post", label=f"nested: p step after {inner} lower steps")
    a.axhline(100 * best, ls=":", c="gray", label="smallest p_z with L = 0")
    a.set(title="C  Single loop (TTSA) vs wait-for-convergence", xlabel="lower-level steps (compute)",
          ylabel="p_z [cm]")
    a.legend(fontsize=8)

    a = ax[1, 1]
    a.fill_between(tau, -3, 0, color="0.9")
    a.plot(tau, 100 * M, "C3--", label="reference, p_z = 0 (under the floor)")
    a.plot(tau, 100 * s_before, "C3", label="robot foot, p_z = 0")
    a.plot(tau, 100 * (M + p_final), "C0--", label=f"reference, p_z = {100 * p_final:.1f} cm")
    a.plot(tau, 100 * s_after, "C0", label="robot foot, learned p_z")
    a.set(title="D  Foot height before / after", xlabel="gait phase", ylabel="height [cm]", ylim=(-3, 8))
    a.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
