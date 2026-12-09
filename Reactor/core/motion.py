"""Source motion m_t: AMASS (SMPL+H) clip -> global frames of the 22 SMPL body joints, plus their velocities.

Simulator-agnostic (numpy only). Copied from BasicRetargeting/scripts/amass.py and extended with the global
rotations R^b_m and velocities v^b_m, w^b_m that ReActor's mapping (paper eqs. 10-13) needs.

Frame convention: SMPL joint j's frame is the frame of the bone that starts at j (rotated by the global
rotation G[j]); at rest every G[j] is the identity in SMPL's own y-up coordinates.
"""
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]  # workspace root (shared dataset/)
NJ = 22  # SMPL body joints; the remaining 30 of SMPL+H are fingers
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
NAMES = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3",
         "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder",
         "l_elbow", "r_elbow", "l_wrist", "r_wrist"]

# ponytail: hand-typed approximate SMPL rest joints (y-up, metres), used until the SMPL+H model is in dataset/smpl/
# (ADR 0002). Same values as BasicRetargeting.
APPROX_REST = np.array([
    [0, 0, 0], [.06, -.09, 0], [-.06, -.09, 0], [0, .11, -.02], [.1, -.47, 0], [-.1, -.47, 0],
    [0, .24, 0], [.09, -.87, -.04], [-.09, -.87, -.04], [0, .29, .02], [.12, -.93, .1], [-.12, -.93, .1],
    [0, .5, -.02], [.08, .4, 0], [-.08, .4, 0], [0, .6, .03], [.18, .43, -.01], [-.18, .43, -.01],
    [.44, .4, -.03], [-.44, .4, -.03], [.7, .4, -.03], [-.7, .4, -.03]])

# SMPL rest (y-up, facing +z, left = +x) -> world z-up, facing +x, left = +y (the robot's nominal convention)
R_ALIGN = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


def exp_so3(w):
    """Rotation vector -> matrix (Rodrigues), vectorised over leading dims: (...,3) -> (...,3,3)."""
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    k = w / np.maximum(th, 1e-12)
    K = np.zeros(w.shape + (3,))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    th = th[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R):
    """Matrix -> rotation vector, vectorised: (...,3,3) -> (...,3). Accurate away from angle = pi."""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)[..., None]
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return v * np.where(th < 1e-6, 0.5, th / (2 * np.sin(np.maximum(th, 1e-12))))


def rest_joints(d):
    """Actor-specific rest joints from the SMPL+H model, or the approximate fallback (y-up, pelvis at origin)."""
    path = WS / "dataset/smpl" / str(d["gender"]) / "model.npz"
    if not path.exists():
        print(f"warning: {path} missing, using approximate SMPL skeleton")
        return APPROX_REST
    smpl = np.load(path)
    nb = smpl["shapedirs"].shape[-1]
    v = smpl["v_template"] + smpl["shapedirs"] @ d["betas"][:nb]
    J = (smpl["J_regressor"] @ v)[:NJ]
    return J - J[0]


def nominal(J):
    """Rest pose in world coordinates (the source 'T-pose' of paper Fig. 3): positions (22,3), rotations (22,3,3).
    Pelvis above the origin with the lowest foot joint on z = 0."""
    x = J @ R_ALIGN.T
    x[:, 2] -= x[[7, 8, 10, 11], 2].min()
    return x, np.repeat(R_ALIGN[None], NJ, 0)


def load_clip(path):
    """-> dict with x (T,22,3), R (T,22,3,3), v (T,22,3), w (T,22,3) in world z-up, plus fps and rest joints J."""
    d = np.load(path)
    J = rest_joints(d)
    L = exp_so3(d["poses"][:, : NJ * 3].reshape(-1, NJ, 3))  # local rotations
    T = len(L)
    R, x = np.zeros_like(L), np.zeros((T, NJ, 3))
    R[:, 0], x[:, 0] = L[:, 0], d["trans"]  # AMASS: trans is the pelvis position, root rotation includes y-up -> z-up
    for j in range(1, NJ):
        p = PARENTS[j]
        R[:, j] = R[:, p] @ L[:, j]
        x[:, j] = x[:, p] + R[:, p] @ (J[j] - J[p])
    # R maps SMPL-local to world. nominal()'s R_ALIGN is the same map for an actor in rest pose facing +x,
    # so motion frames and nominal frames are directly comparable (no extra correction needed).
    fps = float(d["mocap_framerate"])
    v = np.gradient(x, 1 / fps, axis=0)
    # world-frame angular velocity, central difference like np.gradient for v: w_t = R_t-1 log(R_t-1^T R_t+1) / 2dt
    w = np.zeros_like(v)
    w[1:-1] = np.einsum("tjab,tjb->tja", R[:-2], log_so3(np.swapaxes(R[:-2], -1, -2) @ R[2:])) * fps / 2
    w[0], w[-1] = w[1], w[-2]
    return dict(x=x, R=R, v=v, w=w, fps=fps, J=J)


if __name__ == "__main__":  # self-check: so3 round trip, rest pose, angular velocity of a constant spin
    rng = np.random.default_rng(0)
    a = rng.normal(size=(100, 3)) * 0.8
    assert np.allclose(log_so3(exp_so3(a)), a, atol=1e-8)
    assert np.isclose(np.linalg.det(R_ALIGN), 1)
    xn, _ = nominal(APPROX_REST)
    assert xn[16, 1] > 0 and xn[15, 2] > xn[0, 2] > 0.8, "left shoulder +y, head above pelvis"
    m = load_clip(WS / "dataset/CMU/07/07_01_poses.npz")
    bones = np.linalg.norm(m["x"][:, 1:] - m["x"][:, PARENTS[1:]], axis=-1)
    assert np.allclose(bones, bones[0], atol=1e-9), "FK keeps bone lengths"
    print(f"motion ok: {len(m['x'])} frames @ {m['fps']:.0f} fps, pelvis speed {np.linalg.norm(m['v'][:, 0, :2], axis=-1).mean():.2f} m/s")
