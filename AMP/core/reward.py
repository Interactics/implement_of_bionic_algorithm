"""Task reward r_g and the AMP reward mix (AMP ADR 0001), simulator-free (torch).

  r_g = w_v exp(-||v*_xy - v_xy|| / sigma_v) + w_w exp(-|w*_z - w_z| / sigma_w)     (base-frame velocities)
  r   = 0.35 r_g + 0.65 r_s
"""
import torch

W_V, W_W = 1.5, 0.5
SIGMA_V, SIGMA_W = 0.25, 0.25          # m/s, rad/s (AMP ADR 0001: a scale inside the exponent; tune if needed)
W_TASK, W_STYLE = 0.35, 0.65


def task_reward(cmd, v_b, w_b, w_v=W_V, w_w=W_W, sigma_v=SIGMA_V, sigma_w=SIGMA_W):
    """cmd (N,3) = (v*_x, v*_y, w*_z); v_b, w_b (N,3) base-frame velocities -> (N,), in [0, w_v + w_w]."""
    e_v = (cmd[:, :2] - v_b[:, :2]).norm(dim=-1)
    e_w = (cmd[:, 2] - w_b[:, 2]).abs()
    return w_v * torch.exp(-e_v / sigma_v) + w_w * torch.exp(-e_w / sigma_w)


def mix(r_g, r_s, w_task=W_TASK, w_style=W_STYLE):
    return w_task * r_g + w_style * r_s
