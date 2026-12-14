"""AMP discriminator D(s, s') with the least-squares GAN loss and a gradient penalty (AMP ADR 0001).

  L_D = E_M[(D - 1)^2] + E_pi[(D + 1)^2] + (w_gp / 2) E_M[ ||grad_x D||^2 ]
  r_s = max[0, 1 - 0.25 (D - 1)^2]          (in [0, 1]; 1 when D says "reference", 0 when D <= -1)

M = reference transitions, pi = policy transitions (replay buffer). Inputs are normalized with running statistics of
both sources; the penalty is taken with respect to the normalized input, i.e. what the MLP sees.
"""
import torch
from torch import nn

from rsl_rl.modules.normalization import EmpiricalNormalization


class Discriminator(nn.Module):
    def __init__(self, in_dim, hidden=(1024, 512), w_gp=10.0):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.norm = EmpiricalNormalization(in_dim)
        self.w_gp = w_gp

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(-1)

    @torch.no_grad()
    def style_reward(self, x):
        d = self.forward(x)
        return (1 - 0.25 * (d - 1) ** 2).clamp(min=0)

    def loss(self, ref, pol):
        """-> (total loss, dict of logged scalars). Updates the input normalizer first (training mode only)."""
        if self.training:
            self.norm.update(torch.cat([ref, pol]))
        ref_n = self.norm(ref).detach().requires_grad_(True)
        d_ref = self.net(ref_n).squeeze(-1)
        d_pol = self.net(self.norm(pol)).squeeze(-1)
        l_ref = ((d_ref - 1) ** 2).mean()
        l_pol = ((d_pol + 1) ** 2).mean()
        grad, = torch.autograd.grad(d_ref.sum(), ref_n, create_graph=True)
        gp = grad.pow(2).sum(-1).mean()
        total = l_ref + l_pol + 0.5 * self.w_gp * gp
        return total, dict(loss=total.item(), loss_ref=l_ref.item(), loss_pol=l_pol.item(), grad_pen=gp.item(),
                           d_ref=d_ref.mean().item(), d_pol=d_pol.mean().item())
