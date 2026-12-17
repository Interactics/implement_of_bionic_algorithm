"""Kinematic evaluation metrics (paper Tab. 3), simulator-agnostic: the backend measures per-frame quantities,
this file turns them into the numbers of the table. Same definitions as BasicRetargeting/scripts/metrics.py.

  penetration  share of frames with penetration > 1 cm, mean depth over those frames (deepest contact per frame)
  sliding      mean horizontal foot speed while the reference foot is in contact
  floating     mean foot-floor gap while the reference foot is in contact
  reference_contact  source foot joints low (< 5 cm above their 5th-percentile height) and slow (< 0.3 m/s)
                     flat=True (ADR 0012, "strict"): ankle AND toe low and slow (< 0.1 m/s by STRICT_V), i.e. flat-foot
                     stance only. The default (ankle OR toe) also counts heel-off, where the human rolls over the toe and
                     the ankle moves at 10-20 cm/s; a robot foot without a toe joint has to move there.
"""
import numpy as np

PEN_THR = 0.01
STRICT_V = 0.1                     # strict reference contact: horizontal speed limit [m/s]
SMPL_FEET = [(7, 10), (8, 11)]  # (ankle, toe), left / right


def reference_contact(x, fps, h=0.05, v=0.3, flat=False):
    """Source joints (T,22,3) -> (T,2) bool foot contact, left/right. flat: ankle and toe both in contact."""
    C = np.full((len(x), 2), flat)
    for s, joints in enumerate(SMPL_FEET):
        for j in joints:
            z = x[:, j, 2] - np.percentile(x[:, j, 2], 5)
            speed = np.linalg.norm(np.gradient(x[:, j, :2], axis=0), axis=-1) * fps
            ok = (z < h) & (speed < v)
            C[:, s] = C[:, s] & ok if flat else C[:, s] | ok
    return C


def strict_contact(x, fps):
    return reference_contact(x, fps, v=STRICT_V, flat=True)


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


def table(ground, self_pen, foot_xy, gap, contact, fps, strict=None):
    """strict: optional second contact mask (strict_contact) -> slide_strict_cm_s, float_strict_cm."""
    gt, gc = penetration(ground)
    st, sc = penetration(self_pen)
    out = dict(ground_time=gt, ground_cm=gc, self_time=st, self_cm=sc,
               slide_cm_s=sliding(foot_xy, contact, fps), float_cm=floating(gap, contact),
               contact_frac=float(contact.mean()))
    if strict is not None:
        out |= dict(slide_strict_cm_s=sliding(foot_xy, strict, fps), float_strict_cm=floating(gap, strict))
    return out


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
    x[:, 10, 0] = np.arange(T) * 0.01                      # left toe moves 30 cm/s: flat contact off, "any" contact stays
    assert reference_contact(x, fps)[:14, 0].all() and not strict_contact(x, fps)[:, 0].any()
    assert "slide_strict_cm_s" in table(np.zeros(T), np.zeros(T), xy, np.zeros((T, 2)), C, fps, C)
    print("metrics ok")
