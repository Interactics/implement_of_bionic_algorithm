# ADR 0008 · S3: learn the retargeting parameters p with TTSA (paper Sec. 4) during PPO

**Status:** proposed (2026-12-09), waiting for the user's go

## Context
S2 trains the policy for a fixed reference ($p = 0$). S3 closes the bilevel loop: while PPO runs, the parameters
$p = (p^b_\text{pos}, p^b_\text{ori}, p_z)$ of eqs. 10–11 are updated so that the reference becomes one the robot can
actually follow. S1b/S2 showed what $p$ should fix: arm error 6–8 cm (G1's arms are shorter than one global scale
$s$ predicts), feet floating 1–3 cm in IK, and the 05_06 forward bend beyond G1's waist limit.

Paper, Sec. 4 (eqs. 3, 6, 7): single loop, one $p$ update per RL iteration
$$p \leftarrow P_\mathcal{P}\big(p - \eta\, \tilde d_p L\big),\qquad
\tilde d_p L = \frac{1}{|\mathcal D|}\sum_{(s_t, g_t)\in\mathcal D} (1-\alpha)\,\partial_{g_t}\ell(g_t - s_t)\; d_p g_t$$
with $\ell$ from eq. 17 ($w_x = 10$, $w_R = 1$, $w_v = w_\omega = 0$, Tab. 2), $\mathcal D$ the state–reference
pairs of the current rollout with $\psi_t = 1$, $P_\mathcal{P}$ the projection onto balls of radius
$\delta_\text{pos} = \delta_\text{ori} = \delta_z = 0.5$ (eq. 14, `core.reference.project`). The paper gives no
values for $\alpha$ and $\eta$; only their product $(1-\alpha)\eta$ matters.

## Decision
| Part | Choice | Why |
|---|---|---|
| Gradient | `core/upper.py`: torch re-implementation of eqs. 10–11 for the sampled frames, $\ell$ of eq. 17, autograd w.r.t. $p$; the robot state $s_t$ is a constant (that *is* the $\partial_{s}\ell\,d_p s = -\alpha\,\partial_g\ell\, d_p g$ assumption folded into $1-\alpha$) | exact $\partial_g \ell\, d_p g$ with no hand-derived Jacobians; sim-agnostic |
| Data $\mathcal D$ | the env records (clip, frame, 14 sim frames) for every step of the rollout (32 × 96 ≈ 3k pairs), skipping the step a robot falls | eq. 7 |
| One $p$ | shared by all clips (it describes the morphology pair, not a motion) | paper |
| Step | $(1-\alpha)\eta$ chosen from the first iterations' gradient norm so that $p_\text{pos}$ moves ≲ 1 mm / iteration; plain projected SGD as eq. 3 | values not in the paper |
| Hook | `runner.iteration_callbacks` (rsl_rl) → compute $\tilde d_p L$, update $p$, rebuild $g$ for all clips (numpy, ms) | no change to rsl_rl |
| Start | resume from the S2b policy (all 5 clips), then 1000+ iterations with $p$ updates | the paper trains both from scratch for 20k iterations; we can't afford that on the M1 |
| RSI | keep IK start states from $p = 0$; re-run IK for the current $p$ every 100 iterations (≈ 15 s for 5 clips) | start states drift from $g(p)$ as $p$ moves; the paper's learned init with $\psi$ avoids IK entirely and stays an option |
| Logging | $\|p_\text{pos}\|$ per pair, $p_z$, upper loss $L$, written to TensorBoard and `p.npz` next to each checkpoint | see which pairs move |

Files: `Reactor/core/upper.py` (new), `Reactor/core/reference.py` unchanged (numpy path for rendering/eval),
`tracking_env.py` (record $\mathcal D$, `set_params(p)`), `Reactor/train.py --ttsa`.

Success for S3: on the same 5 clips, compared to S2b ($p = 0$) at equal iterations: lower upper loss $L$ and body
error, foot floating/sliding not worse, root wrench not higher; $p$ stays well inside the bounds; arms move
inward (shorter reach) as S1b predicts.

## Consequences
- S4 becomes a three-way comparison (IK, S2b with $p = 0$, S3 with learned $p$) on Tab. 3 metrics, all from the same
  eval script.
- The Isaac Lab port keeps `core/upper.py` as is; only the env's data recording changes.
- If $p$ oscillates (policy and $p$ chasing each other), lower $\eta$ or update every $k$ iterations (the two-timescale
  idea: $p$ slower than $\phi$).
