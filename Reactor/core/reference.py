"""Retargeting parameterization (paper Sec. 5): source motion m_t -> robot reference g_t = f(m_t, p).

Simulator-agnostic (numpy). The robot side enters only as arrays: nominal frames of the paired target bodies.

  calibrate   eqs. (8)-(9): global scale s and nominal transforms (x_nom, R_nom) from the two nominal poses
  vertical    per-motion vertical offset z_nom(p): the lowest foot target touches the floor (ADR 0011: for every p)
  reference   eqs. (10)-(13): target frames x_g, R_g, v_g, w_g for every pair b and frame t
  project     eq. (14): Euclidean projection P_P onto the norm balls of the parameters
  remove_common  (ours, ADR 0008/0012) take the common translation of all pairs out of p_pos, in world coordinates

Parameters p (all in local nominal coordinates): p["pos"] (B,3), p["ori"] (B,3) rotation vectors, p["z"] scalar.
"""
import numpy as np

from Reactor.core.motion import exp_so3


def zero_params(B):
    return dict(pos=np.zeros((B, 3)), ori=np.zeros((B, 3)), z=0.0)


def calibrate(xs, Rs, src, xt, Rt, root=0):
    """xs, Rs: source nominal frames of all source joints (J,3), (J,3,3); src: (B,) source index of each pair;
    xt, Rt: target nominal frames of the paired bodies (B,3), (B,3,3); root: pair index of the root pair.
    Both nominal poses stand on z = 0, roots above the origin. -> dict(s, x_nom (B,3), R_nom (B,3,3), src)."""
    s = xt[root, 2] / xs[src[root], 2]                       # s = h_target / h_source (root height ratio)
    RsT = np.swapaxes(Rs[src], -1, -2)
    x_nom = np.einsum("bij,bj->bi", RsT, xt - s * xs[src])   # eq. (8)
    R_nom = RsT @ Rt                                          # eq. (9)
    return dict(s=s, x_nom=x_nom, R_nom=R_nom, src=np.asarray(src))


def _offset(m, c, p):
    """R^b_m (R^b_nom p^b_pos + x^b_nom): the rotated nominal offset, (T,B,3)."""
    local = np.einsum("bij,bj->bi", c["R_nom"], p["pos"]) + c["x_nom"]
    return np.einsum("tbij,bj->tbi", m["R"][:, c["src"]], local)


def vertical(m, c, feet, h_feet, p=None, foot_off=None):
    """z_nom so that the lowest paired foot frame over the whole clip sits at its nominal height h_feet (len(feet),),
    with the offsets p["pos"], p["ori"] of p (default 0); p["z"] is not used here, eq. (10) adds it on top.
    ponytail: one offset per clip from the min foot height (PHC-style); p_z then learns the rest (Sec. 5).
    ADR 0011: recompute it whenever p changes (set_params), so learned p_pos offsets cannot push the feet under the
    floor; with p_z >= 0 (project(..., z_min=0)) no foot target is ever below its standing height."""
    p = zero_params(len(c["src"])) if p is None else p
    z = (_offset(m, c, p) + c["s"] * m["x"][:, c["src"]])[:, feet, 2]
    if foot_off is not None:     # ADR 0013: the foot is a point fixed in the pair's frame (no foot body), (F,3)
        R = (m["R"][:, c["src"]] @ c["R_nom"] @ exp_so3(p["ori"]))[:, feet]
        z = z + np.einsum("tfij,fj->tfi", R, np.asarray(foot_off))[..., 2]
    return float(np.max(np.asarray(h_feet) - z.min(0)))  # no foot below its nominal height, the lowest one on it


def reference(m, c, p, z_nom):
    """Eqs. (10)-(13). m: motion dict (x, R, v, w over all source joints); c: calibrate(); p: params.
    -> dict x (T,B,3), R (T,B,3,3), v (T,B,3), w (T,B,3)."""
    off = _offset(m, c, p)
    ez = np.array([0.0, 0.0, 1.0])
    return dict(
        x=off + c["s"] * m["x"][:, c["src"]] + (z_nom + p["z"]) * ez,           # (10)
        R=m["R"][:, c["src"]] @ c["R_nom"] @ exp_so3(p["ori"]),                 # (11)
        v=np.cross(m["w"][:, c["src"]], off) + c["s"] * m["v"][:, c["src"]],    # (12)
        w=m["w"][:, c["src"]].copy(),                                            # (13)
    )


def project(p, d_pos, d_ori, d_z, z_min=None):
    """Eq. (14): ||p_pos|| <= d_pos, ||p_ori|| <= d_ori (per pair), |p_z| <= d_z.
    z_min (ADR 0011): lower bound of p_z in place of -d_z; 0 keeps the lowest foot target on the floor."""
    def ball(a, r):
        n = np.linalg.norm(a, axis=-1, keepdims=True)
        return a * np.minimum(1, r / np.maximum(n, 1e-12))
    z_lo = -d_z if z_min is None else z_min
    return dict(pos=ball(p["pos"], d_pos), ori=ball(p["ori"], d_ori), z=float(np.clip(p["z"], z_lo, d_z)))


def remove_common(p_pos, R_t):
    """p_pos (B,3) in local nominal coordinates, R_t (B,3,3) nominal target frames (world at nominal: R_s R_nom).
    The world offset of pair b at nominal is R_t^b p^b; subtract its mean over the pairs and rotate back, so the
    parameters cannot shift the whole character (ADR 0008 amendment). ADR 0012: done in world coordinates; the mean
    of the local vectors is not the common shift once the frames differ (T-pose arm frames are 90-115 deg off)."""
    w = np.einsum("bij,bj->bi", R_t, p_pos)
    return np.einsum("bji,bj->bi", R_t, w - w.mean(0))


if __name__ == "__main__":  # self-check
    from Reactor.core.motion import NJ, WS, APPROX_REST, load_clip, nominal

    rng = np.random.default_rng(0)
    xs, Rs = nominal(APPROX_REST)
    src = np.array([0, 4, 7, 16, 20])
    xt = xs[src] * 0.8 + rng.normal(size=(5, 3)) * 0.02
    xt[0, :2] = 0
    Rt = exp_so3(rng.normal(size=(5, 3)))
    c = calibrate(xs, Rs, src, xt, Rt)

    # 1. defining property of eqs. (8)-(9): the nominal source pose maps exactly onto the nominal target, p = 0
    m0 = dict(x=xs[None], R=Rs[None], v=np.zeros((1, NJ, 3)), w=np.zeros((1, NJ, 3)))
    g = reference(m0, c, zero_params(5), 0.0)
    assert np.allclose(g["x"][0], xt) and np.allclose(g["R"][0], Rt), "nominal -> target"

    # 2. eq. (12) is the time derivative of eq. (10) (constant p): compare with finite differences on a real clip
    m = load_clip(WS / "dataset/CMU/07/07_01_poses.npz")
    p = dict(pos=rng.normal(size=(5, 3)) * 0.05, ori=rng.normal(size=(5, 3)) * 0.2, z=0.01)
    g = reference(m, c, p, 0.0)
    fd = np.gradient(g["x"], 1 / m["fps"], axis=0)
    err = np.abs(fd - g["v"])[1:-1].max()
    assert err < 0.05, f"eq. 12 vs finite differences: {err:.3f} m/s"

    # 3. z_nom puts the lowest foot on its nominal height; 4. projection stays inside the balls, keeps inner points
    feet = [1, 2]
    zn = vertical(m, c, feet, xt[feet, 2])
    gz = reference(m, c, zero_params(5), zn)["x"][:, feet, 2]
    assert np.all(gz.min(0) >= xt[feet, 2] - 1e-9) and np.isclose((gz.min(0) - xt[feet, 2]).min(), 0)
    q = project(dict(pos=np.ones((5, 3)), ori=np.full((5, 3), 0.01), z=-1.0), 0.1, 0.2, 0.05)
    assert np.allclose(np.linalg.norm(q["pos"], axis=-1), 0.1) and np.allclose(q["ori"], 0.01) and q["z"] == -0.05
    assert project(q, 0.1, 0.2, 0.05, z_min=0.0)["z"] == 0.0

    # 5. ADR 0011: z_nom(p) keeps the lowest foot target on its nominal height for any offsets p (p_z = 0)
    p = dict(pos=rng.normal(size=(5, 3)) * 0.05, ori=rng.normal(size=(5, 3)) * 0.2, z=0.0)
    gz = reference(m, c, p, vertical(m, c, feet, xt[feet, 2], p))["x"][:, feet, 2]
    assert np.all(gz.min(0) >= xt[feet, 2] - 1e-9) and np.isclose((gz.min(0) - xt[feet, 2]).min(), 0)
    # 6. ADR 0012: remove_common leaves no world-frame common shift, keeps the differences between pairs, is idempotent
    R_t = Rs[src] @ c["R_nom"]
    assert np.allclose(R_t, Rt)
    q = remove_common(p["pos"], R_t)
    w0, w1 = np.einsum("bij,bj->bi", R_t, p["pos"]), np.einsum("bij,bj->bi", R_t, q)
    assert np.allclose(w1.mean(0), 0) and np.allclose(w1 - w1[0], w0 - w0[0]) and np.allclose(remove_common(q, R_t), q)
    print(f"reference ok: s = {c['s']:.3f}, eq. 12 max error {err * 100:.2f} cm/s, z_nom = {zn * 100:.1f} cm")
