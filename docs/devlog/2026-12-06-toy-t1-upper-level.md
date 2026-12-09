# 2026-12-06 — Toy T1: upper-level optimization (paper Sec. 4, eqs. 3–7)

**Blocks changed:** none in the main pipeline. New stand-alone toy `toys/t1_upper_level.py` (numpy only, ~10 s). It previews the future *Parameter optimization* block (upper level).

## Why
Sec. 4 is the hardest part of the paper. This toy makes it concrete with one parameter, the vertical offset $p_z$, on a source foot that stands 2 cm **under** the floor (a typical AMASS artifact).

## Setup
- Source foot height $m_t$ (one gait cycle), reference $g_t = m_t + p_z$.
- "Policy" $\phi_t$ = commanded foot height; "physics" $s_t = \mathrm{softplus}(\phi_t)$ (the floor).
- Lower level: $\max_\phi\; -\overline{(g-s)^2} - \lambda\,\overline{(\Delta\phi)^2}$, solved by noisy gradient ascent (the noise stands in for RL's sampled rollouts).
- Upper level: $\min_{p_z} L = \overline{(g - s^*)^2}$, updated with eq. (3) $p \leftarrow P_{\mathcal P}(p - \eta\,\tilde d_p L)$ and eq. (6)/(7) $\tilde d_p L = (1-\alpha)\,\overline{2(g-s)}$.

![T1 results](media/2026-12-06-t1-upper-level.png)

## Results
| Panel | What it shows | Number |
|---|---|---|
| A brute force | Solve the lower level fully for each $p_z$: $L$ drops to 0 once $p_z \ge 2$ cm | 26 full solves = 78,000 lower steps |
| B gradient | Eq. (6) with $\alpha = 0$ matches the true gradient (re-solved lower level, finite differences); $\alpha = 0.5$ has the same sign, just half as big | – |
| C TTSA vs nested | Single loop reaches 95 % of 2 cm after **58** lower steps; waiting 400 steps per $p$ update needs **400** and overshoots | 7× less compute |
| D before/after | Stance tracking error 20 mm → 0.1 mm | $p_z$ = 2.1 cm |

## Takeaways
- The upper loss only asks "can the robot follow?", so $p_z$ stops near the first value where it can (2 cm). It does not keep growing: once the error is 0, the gradient is 0.
- $\alpha$ only rescales the step (it can be absorbed into $\eta$). Here $\alpha = 0$ is even exact: floor-clamped frames don't move when the reference moves (sensitivity 0), and free frames have no error.
- TTSA works because $p$ moves slowly (small $\eta$) while the policy moves fast, so the policy is always roughly converged for the current $p$.
- Limitation: a real RL policy is not a per-frame height; the next toys (T4–T6) put this update into the MuJoCo tracking loop.
