"""AMP discriminator D(s, s') with the least-squares GAN loss and a gradient penalty (AMP ADR 0001).

  gp_form "paper"  L_D = E_M[(D - 1)^2] + E_pi[(D + 1)^2] + (w_gp / 2) E_M[ ||grad_x D||^2 ]      (Eq. 3, default)
  gp_form "code"   L_D = 0.5 (E_M[(D - 1)^2] + E_pi[(D + 1)^2]) + w_gp E_M[ ||grad_x D||^2 ]
                   (authors' amp_ppo.py: amp_loss = 0.5 (expert + policy), grad_pen = lambda_ ||g||^2, lambda_ = 10)
  r_s = max[0, 1 - 0.25 (D - 1)^2]          (in [0, 1]; 1 when D says "reference", 0 when D <= -1)

M = reference transitions, pi = policy transitions (replay buffer). Inputs are normalized with running statistics of
both sources; the penalty is taken with respect to the normalized input, i.e. what the MLP sees.
"""
import torch
from torch import nn

from rsl_rl.modules.normalization import EmpiricalNormalization


GP_FORMS = ("paper", "code")
ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU}   # paper: ELU; authors' code: ReLU


class Discriminator(nn.Module):
    def __init__(self, in_dim, hidden=(1024, 512), w_gp=10.0, activation="elu", gp_form="paper"):
        super().__init__()
        if gp_form not in GP_FORMS:
            raise ValueError(f"gp_form {gp_form!r} not in {GP_FORMS}")
        self.gp_form = gp_form
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), ACTIVATIONS[activation]()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.norm = EmpiricalNormalization(in_dim)
        self.w_gp = w_gp

    def param_groups(self, wd_trunk=0.0, wd_head=0.0):
        """Adam parameter groups; authors' code: weight decay 1e-3 on the trunk, 1e-1 on the output layer."""
        head = list(self.net[-1].parameters())
        trunk = [p for m in list(self.net)[:-1] for p in m.parameters()]
        return [dict(params=trunk, weight_decay=wd_trunk), dict(params=head, weight_decay=wd_head)]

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
        if self.gp_form == "paper":
            total = l_ref + l_pol + 0.5 * self.w_gp * gp
        else:
            total = 0.5 * (l_ref + l_pol) + self.w_gp * gp
        return total, dict(loss=total.item(), loss_ref=l_ref.item(), loss_pol=l_pol.item(), grad_pen=gp.item(),
                           d_ref=d_ref.mean().item(), d_pol=d_pol.mean().item())
