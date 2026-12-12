"""Upper level (paper Sec. 4): gradient estimate of eqs. 6-7 for the retargeting parameters p (torch, sim-agnostic).

  d~_p L = 1/|D| sum_D (1 - alpha) d_g l(g_t - s_t) d_p g_t

g_t(p) is eqs. 10-11 re-implemented in torch for the sampled frames; the simulated frames s_t are constants, which
is exactly the assumption d_p s = alpha d_p g folded into the factor (1 - alpha). Loss l: eq. 17 with Tab. 2 weights
(w_x = 10, w_R = 1, w_v = w_w = 0, so velocities (eqs. 12-13) drop out).
"""
import numpy as np
import torch

W_X, W_R = 10.0, 1.0


def exp_so3(w):
    """Rotation vectors (...,3) -> matrices (...,3,3), differentiable at 0."""
    th2 = (w * w).sum(-1, keepdim=True)[..., None]
    th = torch.sqrt(th2 + 1e-12)
    K = torch.zeros(w.shape + (3,), dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    K = K - K.transpose(-1, -2)
    small = th2 < 1e-8                                   # Taylor: sin(t)/t ~ 1 - t^2/6, (1-cos t)/t^2 ~ 1/2 - t^2/24
    a = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-12))
    return torch.eye(3, dtype=w.dtype) + a * K + b * K @ K


def reference_frames(x_m, R_m, c, p, z_nom):
    """Eqs. 10-11. x_m (N,B,3), R_m (N,B,3,3): source frames of the paired joints; c: calibrate() (numpy);
    p: dict of torch tensors pos (B,3), ori (B,3), z (); z_nom (N,). -> x_g (N,B,3), R_g (N,B,3,3)."""
    T = lambda a: torch.as_tensor(a, dtype=torch.float64)
    R_nom, x_nom = T(c["R_nom"]), T(c["x_nom"])
    local = torch.einsum("bij,bj->bi", R_nom, p["pos"]) + x_nom
    x = torch.einsum("nbij,bj->nbi", R_m, local) + c["s"] * x_m
    x = x + (z_nom[:, None, None] + p["z"]) * torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    R = R_m @ R_nom @ exp_so3(p["ori"])
    return x, R


def loss(x_g, R_g, x_s, R_s):
    """Eq. 17 summed over pairs, averaged over samples (eqs. 15-16, geodesic rotation error)."""
    tr = (R_s * R_g).sum((-1, -2))
    th2 = torch.acos(((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)) ** 2
    return (W_X * ((x_g - x_s) ** 2).sum(-1) + W_R * th2).sum(-1).mean()


def gradient(x_m, R_m, z_nom, x_s, R_s, c, p, alpha=0.0):
    """-> (L, grad dict pos (B,3), ori (B,3), z float) of eqs. 6-7 at p (numpy dicts in and out).
    z_nom is the value the batch was collected with and is held constant: since ADR 0011 it depends on p (a min over
    the clip's frames, non-smooth), and its derivative is left out, like the robot state s (eq. 7)."""
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
    pt = {k: T(v).clone().requires_grad_(True) for k, v in p.items()}
    x_g, R_g = reference_frames(T(x_m), T(R_m), c, pt, T(z_nom))
    L = loss(x_g, R_g, T(x_s), T(R_s))
    L.backward()
    g = {k: (1 - alpha) * pt[k].grad.numpy() for k in pt}
    g["z"] = float(g["z"])
    return float(L.detach()), g


if __name__ == "__main__":  # torch eqs. 10-11 == numpy core.reference; gradient == finite differences
    from Reactor.core import reference as ref
    from Reactor.core.motion import exp_so3 as exp_np
    rng = np.random.default_rng(0)
    N, B, J = 5, 4, 6
    Rr = lambda *s: exp_np(rng.normal(size=s + (3,)))
    c = dict(s=0.85, x_nom=rng.normal(size=(B, 3)) * 0.1, R_nom=Rr(B), src=np.arange(B))
    m = dict(x=rng.normal(size=(N, J, 3)), R=Rr(N, J), v=np.zeros((N, J, 3)), w=np.zeros((N, J, 3)))
    p = dict(pos=rng.normal(size=(B, 3)) * 0.05, ori=rng.normal(size=(B, 3)) * 0.1, z=0.02)
    g_np = ref.reference(m, c, p, 0.03)
    x_t, R_t = reference_frames(torch.as_tensor(m["x"][:, :B]), torch.as_tensor(m["R"][:, :B]), c,
                                {k: torch.as_tensor(v, dtype=torch.float64) for k, v in p.items()}, torch.full((N,), 0.03))
    assert np.allclose(x_t.numpy(), g_np["x"]) and np.allclose(R_t.numpy(), g_np["R"])
    x_s, R_s = g_np["x"] + rng.normal(size=(N, B, 3)) * 0.05, g_np["R"] @ Rr(N, B)
    args = (m["x"][:, :B], m["R"][:, :B], np.full(N, 0.03), x_s, R_s, c)
    L, g = gradient(*args, p)
    h = 1e-6
    for k, idx in [("pos", (2, 1)), ("ori", (1, 0)), ("z", None)]:
        q = {kk: np.copy(v) for kk, v in p.items()}
        if idx is None:
            q["z"] = p["z"] + h
        else:
            q[k][idx] += h
        fd = (gradient(*args, q)[0] - L) / h
        an = g[k] if idx is None else g[k][idx]
        assert abs(fd - an) < 1e-4 * max(1, abs(an)), (k, fd, an)
    print(f"upper ok: torch eqs. 10-11 match numpy, gradient matches finite differences (L = {L:.3f})")
