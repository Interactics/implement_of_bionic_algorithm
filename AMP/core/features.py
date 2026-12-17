"""Discriminator state features s (AMP ADR 0001), simulator-free (torch). Used by the motion export AND the env, so
reference and policy states are computed by the same code.

Per state, everything in the base (pelvis) frame except the joint coordinates:
  joint positions (29) | joint velocities (29) | base linear velocity (3) | base angular velocity (3)
  | end-effector positions relative to the base (4 x 3: left/right hand, left/right foot)
  | base height (1) | projected gravity (3)                                                  -> 80
The discriminator sees a transition (s, s') = 160 numbers.
Joint order = MuJoCo qpos order of the pinned G1 MJCF.
"""
import torch

NJ = 29
EE_BODIES = ["left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link"]
DIM = NJ + NJ + 3 + 3 + 3 * len(EE_BODIES) + 1 + 3   # 80


def quat_wxyz_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def quat_xyzw_to_wxyz(q):
    """Isaac Lab 3.0 root quaternion (x, y, z, w) -> MuJoCo / motion file (w, x, y, z)."""
    return torch.cat([q[..., 3:4], q[..., :3]], -1)


def quat_wxyz_to_xyzw(q):
    return torch.cat([q[..., 1:], q[..., :1]], -1)


def quat_mul_wxyz(a, b):
    """Hamilton product a * b (rotation b first, then a), both (w, x, y, z)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def state_features(root_pos, root_R, lin_vel_w, ang_vel_w, q, qd, ee_pos_w):
    """root_pos (N,3) world (z = height above the flat floor), root_R (N,3,3) base->world, lin/ang_vel_w (N,3) world,
    q, qd (N,29), ee_pos_w (N,4,3) world  ->  (N, DIM)."""
    Rt = root_R.transpose(-1, -2)
    v_b = (Rt @ lin_vel_w[..., None])[..., 0]
    w_b = (Rt @ ang_vel_w[..., None])[..., 0]
    ee_b = torch.einsum("nij,nej->nei", Rt, ee_pos_w - root_pos[:, None])
    g_b = -Rt[..., 2]                                   # R^T (0, 0, -1)
    return torch.cat([q, qd, v_b, w_b, ee_b.flatten(1), root_pos[:, 2:3], g_b], -1)
