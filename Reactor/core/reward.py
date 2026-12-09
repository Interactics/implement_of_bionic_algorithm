"""Tab. 1 reward of the tracking policy, batched over envs (torch, sim-agnostic).

Tracking: negative squared losses of eqs. 15-16; the root pair (index 0) is treated separately, the other
rigid-body pairs are summed. Regularization: torque, joint acc., action rate/acc., root wrench (L1).
"""
import torch

W_TRACK = dict(root_xy=2.0, root_z=10.0, root_ori=2.0, root_v=0.5, root_w=0.5, body_pos=2.0, body_ori=2.0)
SURVIVAL = 20.0
W_REG = dict(torque=1e-4, joint_acc=1e-6, action_rate=1e-2, action_acc=1e-2, root_force=1e-2, root_torque=1e-2)


def geodesic_sq(Ra, Rb):
    """||Log(Ra^T Rb)||^2 = theta^2, for (..., 3, 3) rotation matrices."""
    tr = (Ra * Rb).sum((-1, -2))
    return torch.acos(((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)) ** 2


def tracking(s, g, psi=1.0):
    """s, g: dicts x (N,B,3), R (N,B,3,3), v (N,3), w (N,3) (root velocities, world). -> dict of weighted terms (N,)."""
    dx = g["x"] - s["x"]
    l_R = geodesic_sq(s["R"], g["R"])
    return dict(
        root_xy=-W_TRACK["root_xy"] * (dx[:, 0, :2] ** 2).sum(-1),
        root_z=-W_TRACK["root_z"] * dx[:, 0, 2] ** 2,
        root_ori=-W_TRACK["root_ori"] * l_R[:, 0],
        root_v=-W_TRACK["root_v"] * ((g["v"] - s["v"]) ** 2).sum(-1),
        root_w=-W_TRACK["root_w"] * ((g["w"] - s["w"]) ** 2).sum(-1),
        body_pos=-W_TRACK["body_pos"] * psi * (dx[:, 1:] ** 2).sum((-1, -2)),
        body_ori=-W_TRACK["body_ori"] * psi * l_R[:, 1:].sum(-1),
        survival=torch.full_like(l_R[:, 0], SURVIVAL),
    )


def regularization(tau, qdd, a, a1, a2, f, trq, psi=1.0):
    """tau, qdd: joint torques/accelerations; a, a1, a2: joint actions at t, t-1, t-2; f, trq: root wrench [N, Nm]."""
    return dict(
        torque=-W_REG["torque"] * (tau ** 2).sum(-1),
        joint_acc=-W_REG["joint_acc"] * (qdd ** 2).sum(-1),
        action_rate=-W_REG["action_rate"] * ((a - a1) ** 2).sum(-1),
        action_acc=-W_REG["action_acc"] * ((a - 2 * a1 + a2) ** 2).sum(-1),
        root_force=-W_REG["root_force"] * psi * f.abs().sum(-1),
        root_torque=-W_REG["root_torque"] * psi * trq.abs().sum(-1),
    )


if __name__ == "__main__":  # perfect tracking earns exactly the survival bonus; known errors give known penalties
    N, B = 4, 14
    R = torch.eye(3).expand(N, B, 3, 3).clone()
    g = dict(x=torch.randn(N, B, 3), R=R, v=torch.randn(N, 3), w=torch.randn(N, 3))
    r = tracking(g, g)
    assert torch.allclose(sum(r.values()), torch.full((N,), SURVIVAL))
    s = dict(g, x=g["x"] + torch.tensor([0.0, 0.0, 0.1]))  # everything 10 cm too high
    c, sn = torch.cos(torch.tensor(0.3)), torch.sin(torch.tensor(0.3))
    s["R"] = R.clone()
    s["R"][..., 0, 0], s["R"][..., 0, 1], s["R"][..., 1, 0], s["R"][..., 1, 1] = c, -sn, sn, c  # 0.3 rad yaw
    r = tracking(s, g)
    assert torch.allclose(r["root_z"], torch.full((N,), -10 * 0.01))
    assert torch.allclose(r["body_pos"], torch.full((N,), -2 * 13 * 0.01))
    assert torch.allclose(r["body_ori"], torch.full((N,), -2 * 13 * 0.09), atol=1e-4)
    z = torch.zeros(N, 29)
    reg = regularization(z, z, z + 1, z, z, torch.ones(N, 3), torch.zeros(N, 3))
    assert torch.allclose(reg["action_rate"], torch.full((N,), -0.29)) and torch.allclose(reg["root_force"], torch.full((N,), -0.03))
    print("reward ok")
