"""Per-frame IK: target body frames g_t (positions + orientations of the paired bodies) -> G1 qpos_t.

Damped least squares on the stacked 6D pose error of all pairs, warm-started from the previous frame, joint limits
by clamping. The root pose starts each frame at the pelvis target (pelvis is the root pair), then all 35 DoF refine.
    min_q  sum_b  w_x ||x_b(q) - x_g||^2 + w_R ||Log(R_b(q)^T R_g)||^2
"""
import mujoco
import numpy as np

from Reactor.core.motion import log_so3
from Reactor.sim.mujoco.g1 import body_ids

W_X, W_R, W_ROOT = 1.0, 0.3, 3.0  # rotation weight per rad (~ a 0.3 m lever), root pair counts 3x


def solve(model, data, g, iters_first=100, iters=10, damping=1e-3, max_step=0.2, restart=0.10):
    """g: dict x (T,B,3), R (T,B,3,3). -> Q (T,nq), position error (T,B) [m], rotation error (T,B) [rad].
    If a frame ends with a pair more than `restart` m off, it is re-solved from qpos0 (root at the pelvis target)
    and the better solution is kept: the warm start can get stuck with a limb pinned at its joint limits."""
    bodies = body_ids(model)
    B = len(bodies)
    w = np.full(B, 1.0)
    w[0] = W_ROOT
    W = np.concatenate([np.repeat(w * W_X, 3), np.repeat(w * W_R, 3)])
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    adr, lo, hi = (np.array([model.jnt_qposadr[j] for j in hinges]), model.jnt_range[hinges, 0], model.jnt_range[hinges, 1])
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    J = np.zeros((6 * B, model.nv))

    def errors(q, t):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        X, R = data.xpos[bodies], data.xmat[bodies].reshape(-1, 3, 3)
        return g["x"][t] - X, log_so3(np.swapaxes(R, -1, -2) @ g["R"][t]), R

    def refine(q, t, n):
        q = q.copy()
        q[:3] = g["x"][t, 0]
        mujoco.mju_mat2Quat(q[3:7], g["R"][t, 0].flatten())
        for _ in range(n):
            e_x, e_r, R = errors(q, t)
            mujoco.mj_comPos(model, data)
            for k, b in enumerate(bodies):
                mujoco.mj_jacBody(model, data, jacp, jacr, b)
                J[3 * k:3 * k + 3], J[3 * B + 3 * k:3 * B + 3 * k + 3] = jacp, jacr
            e = np.concatenate([e_x.ravel(), np.einsum("bij,bj->bi", R, e_r).ravel()])  # rotation error in world frame
            JW = J * W[:, None]
            dq = np.linalg.solve(JW.T @ J + damping * np.eye(model.nv), JW.T @ e)
            dq *= min(1.0, max_step / np.abs(dq).max())
            mujoco.mj_integratePos(model, q, dq, 1.0)
            q[adr] = np.clip(q[adr], lo, hi)
        e_x, e_r, _ = errors(q, t)
        return q, np.linalg.norm(e_x, axis=-1), np.linalg.norm(e_r, axis=-1)

    T = len(g["x"])
    Q, ex, er = np.zeros((T, model.nq)), np.zeros((T, B)), np.zeros((T, B))
    q, restarts = model.qpos0.copy(), 0
    for t in range(T):
        q, ex[t], er[t] = refine(q, t, iters_first if t == 0 else iters)
        if ex[t].max() > restart:
            q2, ex2, er2 = refine(model.qpos0, t, iters_first)
            if W_X * (ex2 ** 2).sum() + W_R ** 2 * (er2 ** 2).sum() < W_X * (ex[t] ** 2).sum() + W_R ** 2 * (er[t] ** 2).sum():
                q, ex[t], er[t], restarts = q2, ex2, er2, restarts + 1
        Q[t] = q
    solve.restarts = restarts
    return Q, ex, er


if __name__ == "__main__":  # self-check: targets made from a known G1 pose are recovered
    from Reactor.sim.mujoco.g1 import load

    model, data = load()
    rng = np.random.default_rng(0)
    q_true = model.key("stand").qpos.copy()
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    for j in hinges:  # random pose inside the middle half of each joint range
        lo, hi = model.jnt_range[j]
        q_true[model.jnt_qposadr[j]] = rng.uniform(lo + (hi - lo) / 4, hi - (hi - lo) / 4)
    data.qpos[:] = q_true
    mujoco.mj_kinematics(model, data)
    b = body_ids(model)
    g = dict(x=data.xpos[b][None].copy(), R=data.xmat[b].reshape(1, -1, 3, 3).copy())
    Q, ex, er = solve(model, data, g, iters_first=300)
    assert ex.max() < 5e-3 and er.max() < 0.02, (ex.max(), er.max())
    print(f"ik ok: reachable random pose recovered, max error {ex.max() * 1000:.2f} mm / {np.degrees(er.max()):.2f} deg")
