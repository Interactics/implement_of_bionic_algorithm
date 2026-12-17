"""Task reward r_g and the AMP reward mix (AMP ADR 0001), simulator-free (torch).

  form "abs"     r_g = w_v exp(-||v*_xy - v_xy|| / sigma_v) + w_w exp(-|w*_z - w_z| / sigma_w)   (pilot 1, default)
  form "squared" r_g = w_v exp(-||v*_xy - v_xy||^2 / sigma_v) + w_w exp(-(w*_z - w_z)^2 / sigma_w)
                 (authors' code: legged_robot.py _reward_tracking_*, tracking_sigma 0.25; devlog 2026-12-16-paper-audit)
  r   = w_task r_g + w_style * style_coef * r_s    (paper 0.35 / 0.65; authors' code style_coef = amp_reward_coef 2.0)
Velocities are base-frame. No dt factor (the authors' dt scaling of the tracking scales cancels: 1.5 / dt * dt).
"""
import torch

W_V, W_W = 1.5, 0.5
SIGMA_V, SIGMA_W = 0.25, 0.25          # m/s, rad/s (AMP ADR 0001: a scale inside the exponent; tune if needed)
W_TASK, W_STYLE = 0.35, 0.65


TASK_FORMS = ("abs", "squared")


def task_reward(cmd, v_b, w_b, w_v=W_V, w_w=W_W, sigma_v=SIGMA_V, sigma_w=SIGMA_W, form="abs"):
    """cmd (N,3) = (v*_x, v*_y, w*_z); v_b, w_b (N,3) base-frame velocities -> (N,), in [0, w_v + w_w]."""
    if form not in TASK_FORMS:
        raise ValueError(f"task reward form {form!r} not in {TASK_FORMS}")
    e_v = (cmd[:, :2] - v_b[:, :2]).norm(dim=-1)
    e_w = (cmd[:, 2] - w_b[:, 2]).abs()
    if form == "squared":
        e_v, e_w = e_v ** 2, e_w ** 2
    return w_v * torch.exp(-e_v / sigma_v) + w_w * torch.exp(-e_w / sigma_w)


def mix(r_g, r_s, w_task=W_TASK, w_style=W_STYLE, style_coef=1.0):
    return w_task * r_g + w_style * style_coef * r_s
