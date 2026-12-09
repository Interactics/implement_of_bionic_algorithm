"""Kinematic evaluation metrics (paper Tab. 3), simulator-agnostic: the backend measures per-frame quantities,
this file turns them into the numbers of the table. Same definitions as BasicRetargeting/scripts/metrics.py.

  penetration  share of frames with penetration > 1 cm, mean depth over those frames (deepest contact per frame)
  sliding      mean horizontal foot speed while the reference foot is in contact
  floating     mean foot-floor gap while the reference foot is in contact
  reference_contact  source foot joints low (< 5 cm above their 5th-percentile height) and slow (< 0.3 m/s)
"""
import numpy as np

PEN_THR = 0.01
SMPL_FEET = [(7, 10), (8, 11)]  # (ankle, toe), left / right


def reference_contact(x, fps, h=0.05, v=0.3):
    """Source joints (T,22,3) -> (T,2) bool foot contact, left/right."""
    C = np.zeros((len(x), 2), bool)
    for s, joints in enumerate(SMPL_FEET):
        for j in joints:
            z = x[:, j, 2] - np.percentile(x[:, j, 2], 5)
            speed = np.linalg.norm(np.gradient(x[:, j, :2], axis=0), axis=-1) * fps
            C[:, s] |= (z < h) & (speed < v)
    return C


def penetration(depth):
    """depth (T,) >= 0 -> (share of frames > 1 cm, mean depth of those frames in cm)."""
    bad = depth > PEN_THR
    return float(bad.mean()), float(depth[bad].mean() * 100) if bad.any() else 0.0


def sliding(foot_xy, contact, fps):
    """foot_xy (T,2,2) horizontal foot positions -> mean speed in cm/s over contact frames."""
    speed = np.linalg.norm(np.gradient(foot_xy, axis=0), axis=-1) * fps
    return float(speed[contact].mean() * 100) if contact.any() else 0.0


def floating(gap, contact):
    """gap (T,2) foot-floor distance (>= 0) -> mean in cm over contact frames."""
    return float(np.maximum(gap, 0)[contact].mean() * 100) if contact.any() else 0.0


def table(ground, self_pen, foot_xy, gap, contact, fps):
    gt, gc = penetration(ground)
    st, sc = penetration(self_pen)
    return dict(ground_time=gt, ground_cm=gc, self_time=st, self_cm=sc,
                slide_cm_s=sliding(foot_xy, contact, fps), float_cm=floating(gap, contact),
                contact_frac=float(contact.mean()))


if __name__ == "__main__":  # self-check with hand-made inputs
    T, fps = 30, 30.0
    C = np.ones((T, 2), bool)
    assert np.allclose(penetration(np.full(T, 0.02)), (1, 2)) and penetration(np.zeros(T)) == (0.0, 0.0)
    xy = np.zeros((T, 2, 2))
    xy[:, 0, 0] = np.arange(T) * 0.01  # left foot slides 1 cm/frame = 30 cm/s, right foot still
    assert abs(sliding(xy, C, fps) - 15) < 1e-9, "mean over both feet"
    assert np.isclose(floating(np.full((T, 2), 0.01), C), 1)
    x = np.zeros((T, 22, 3))
    x[:, 7, 2] = x[:, 10, 2] = np.r_[np.zeros(15), np.full(15, 0.2)]  # left foot on floor, then lifted
    x[:, [8, 11], 2] = 0.3
    rc = reference_contact(x, fps)
    assert rc[:14, 0].all() and not rc[16:, 0].any() and rc[:, 1].all()
    print("metrics ok")
