"""AMP motion file (AMP/data/export.py) on the training device: reference transitions (s, s') for the
discriminator and full states for reference state initialization (RSI). Simulator-free (torch)."""
import numpy as np
import torch


class MotionLib:
    def __init__(self, path, device="cpu"):
        z = np.load(path)
        t = lambda k: torch.as_tensor(z[k], device=device, dtype=torch.float32)
        self.feat, self.qpos, self.qvel = t("feat"), t("qpos"), t("qvel")
        self.dt = float(z["dt"])
        self.clips = [str(c) for c in z["clips"]]
        self.joint_names = [str(j) for j in z["joint_names"]]
        start, n = z["clip_start"], z["clip_len"]
        # frames f with f + 1 in the same clip: valid as s for a pair, and as RSI start (one step of motion left)
        self.valid = torch.as_tensor(np.concatenate([np.arange(s, s + k - 1) for s, k in zip(start, n)]),
                                     device=device)
        self.device = device

    @property
    def dim(self):
        return self.feat.shape[1]

    def _frames(self, n):
        return self.valid[torch.randint(0, len(self.valid), (n,), device=self.device)]

    def sample_pairs(self, n):
        f = self._frames(n)
        return torch.cat([self.feat[f], self.feat[f + 1]], -1)

    def sample_states(self, n):
        """-> dict root_pos (n,3), root_quat_wxyz (n,4), lin_vel_w, ang_vel_w (n,3), q, qd (n,29), MuJoCo order."""
        f = self._frames(n)
        Q, V = self.qpos[f], self.qvel[f]
        return dict(root_pos=Q[:, :3], root_quat_wxyz=Q[:, 3:7], lin_vel_w=V[:, :3], ang_vel_w=V[:, 3:6],
                    q=Q[:, 7:], qd=V[:, 6:], frame=f)


def default_states(n, root_height, q_stand, device="cpu"):
    """Standing state in the same dict layout as MotionLib.sample_states (identity heading, zero velocity)."""
    z = torch.zeros(n, 3, device=device)
    pos = z.clone(); pos[:, 2] = root_height
    quat = torch.zeros(n, 4, device=device); quat[:, 0] = 1.0
    q = torch.as_tensor(q_stand, device=device, dtype=torch.float32).expand(n, -1).clone()
    return dict(root_pos=pos, root_quat_wxyz=quat, lin_vel_w=z.clone(), ang_vel_w=z.clone(), q=q,
                qd=torch.zeros_like(q), frame=torch.full((n,), -1, dtype=torch.long, device=device))


def mix_rsi(ref, default, prob, generator=None):
    """Per env: the reference state with probability prob, else the default state. prob = 1 -> ref unchanged."""
    if prob >= 1.0:
        return ref
    n = len(ref["q"])
    use = torch.rand(n, generator=generator, device=ref["q"].device) < prob
    return {k: torch.where(use.view(-1, *([1] * (v.dim() - 1))), v, default[k]) for k, v in ref.items()}
