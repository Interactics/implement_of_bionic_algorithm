"""CPU tests for the vendored authors' algorithm package (AMP_hw.amp_rsl_rl) and a first
implementation-vs-implementation check against our AMP (AMP/core). No simulator, no GPU.

  CUDA_VISIBLE_DEVICES= python -m unittest AMP_hw.tests.test_cpu -v
"""
import unittest

import numpy as np
import torch

from AMP_hw.amp_rsl_rl.algorithms.amp_discriminator import AMPDiscriminator
from AMP_hw.amp_rsl_rl.storage.replay_buffer import ReplayBuffer as TheirReplay
from AMP_hw.amp_rsl_rl.utils.utils import Normalizer
from AMP.core import reward as rw
from AMP.core.discriminator import Discriminator as OurDisc

S, H = 7, (32, 16)            # state dim (D input = 2 S), hidden sizes


def their_loss(disc, ref_s, ref_s2, pol_s, pol_s2, normalizer=None):
    """amp_ppo.py AMPPPO.update, discriminator part, lines 220-236 (verbatim logic, minus the PPO terms)."""
    expert_state, expert_next_state = ref_s, ref_s2
    policy_state, policy_next_state = pol_s, pol_s2
    if normalizer is not None:
        with torch.no_grad():
            policy_state = normalizer.normalize_torch(policy_state, "cpu")
            policy_next_state = normalizer.normalize_torch(policy_next_state, "cpu")
            expert_state = normalizer.normalize_torch(expert_state, "cpu")
            expert_next_state = normalizer.normalize_torch(expert_next_state, "cpu")
    policy_d = disc(torch.cat([policy_state, policy_next_state], dim=-1))
    expert_d = disc(torch.cat([expert_state, expert_next_state], dim=-1))
    expert_loss = torch.nn.MSELoss()(expert_d, torch.ones(expert_d.size()))
    policy_loss = torch.nn.MSELoss()(policy_d, -1 * torch.ones(policy_d.size()))
    amp_loss = 0.5 * (expert_loss + policy_loss)
    grad_pen_loss = disc.compute_grad_pen(ref_s, ref_s2, lambda_=10)     # raw (un-normalized) expert batch
    return amp_loss, grad_pen_loss, expert_loss, policy_loss


def twins(seed=0):
    """Their D and our D (ReLU, code-form loss) with identical weights; our normalizer set to identity."""
    torch.manual_seed(seed)
    theirs = AMPDiscriminator(2 * S, amp_reward_coef=2.0, hidden_layer_sizes=list(H), device="cpu",
                              task_reward_lerp=0.3)
    ours = OurDisc(2 * S, hidden=H, activation="relu", gp_form="code")
    src = list(theirs.trunk.parameters()) + list(theirs.amp_linear.parameters())
    with torch.no_grad():
        for p, q in zip(ours.net.parameters(), src):
            p.copy_(q)
    ours.norm.eps = 0.0                       # (x - 0) / (1 + 0) = x
    ours.eval()                               # no normalizer update inside loss()
    return theirs, ours


def batch(seed=1, n=64):
    g = torch.Generator().manual_seed(seed)
    r = lambda: torch.randn(n, S, generator=g)
    return r(), r(), r() + 0.5, r() - 0.5


class TestTheirs(unittest.TestCase):
    def test_grad_pen_and_loss_terms(self):
        theirs, _ = twins()
        a, b, c, d = batch()
        amp_loss, gp, el, pl = their_loss(theirs, a, b, c, d)
        x = torch.cat([a, b], -1).requires_grad_(True)
        g, = torch.autograd.grad(theirs(x).sum(), x)
        self.assertAlmostEqual(gp.item(), 10 * g.pow(2).sum(-1).mean().item(), places=5)
        self.assertAlmostEqual(amp_loss.item(), 0.5 * (el.item() + pl.item()), places=6)
        self.assertIsInstance(theirs.trunk[1], torch.nn.ReLU)

    def test_amp_reward(self):
        theirs, _ = twins()
        a, b, *_ = batch()
        task = torch.rand(len(a))
        r, d = theirs.predict_amp_reward(a, b, task)
        s = 2.0 * torch.clamp(1 - 0.25 * (d - 1) ** 2, min=0)
        self.assertTrue(torch.allclose(r, (0.7 * s + 0.3 * task[:, None]).squeeze(), atol=1e-6))
        self.assertTrue(theirs.training)       # predict_amp_reward switches back to train()

    def test_replay_wraparound(self):
        rb = TheirReplay(S, 10, "cpu")
        x = torch.arange(14.0)[:, None].repeat(1, S)
        rb.insert(x[:8], x[:8] + 100)
        rb.insert(x[8:], x[8:] + 100)
        self.assertEqual((rb.num_samples, rb.step), (10, 4))
        self.assertTrue(torch.equal(rb.states[:, 0], torch.tensor([10., 11, 12, 13, 4, 5, 6, 7, 8, 9])))
        self.assertTrue(torch.equal(rb.next_states, rb.states + 100))
        np.random.seed(0)
        s, s2 = next(rb.feed_forward_generator(1, 5))
        self.assertEqual(s.shape, (5, S))

    def test_normalizer(self):
        nz = Normalizer(S)
        x = np.random.default_rng(0).normal(3.0, 2.0, (5000, S))
        nz.update(x)
        y = nz.normalize_torch(torch.as_tensor(x, dtype=torch.float32), "cpu")
        self.assertLess(abs(y.mean().item()), 0.02)
        self.assertLess(abs(y.std().item() - 1), 0.02)
        self.assertLessEqual(y.abs().max().item(), 10.0)      # clip_obs


class TestTheirsVsOurs(unittest.TestCase):
    """Same weights, same tensors. With identity normalization the losses and rewards must agree exactly."""

    def test_loss_identity_normalization(self):
        theirs, ours = twins()
        a, b, c, d = batch()
        amp_loss, gp, el, pl = their_loss(theirs, a, b, c, d)
        total, st = ours.loss(torch.cat([a, b], -1), torch.cat([c, d], -1))
        self.assertAlmostEqual(st["loss_ref"], el.item(), places=5)
        self.assertAlmostEqual(st["loss_pol"], pl.item(), places=5)
        self.assertAlmostEqual(10 * st["grad_pen"], gp.item(), places=4)
        self.assertAlmostEqual(total.item(), (amp_loss + gp).item(), places=4)

    def test_style_reward_and_mix(self):
        theirs, ours = twins()
        a, b, *_ = batch()
        task = torch.rand(len(a))
        r_theirs, _ = theirs.predict_amp_reward(a, b, task)
        r_ours = rw.mix(task, ours.style_reward(torch.cat([a, b], -1)), w_task=0.3, w_style=0.7, style_coef=2.0)
        self.assertTrue(torch.allclose(r_theirs, r_ours, atol=1e-6))

    def test_gradient_penalty_input_differs_with_a_real_normalizer(self):
        """Known difference: their GP (amp_ppo.py:235-236) evaluates D directly on the RAW expert batch, i.e. at inputs
        D never sees in the loss or the reward (both normalized), not through the normalizer. Ours penalizes the
        slope at the normalized inputs D is actually trained on. The ratio depends on data and weights."""
        theirs, ours = twins()
        a, b, c, d = batch()
        nz = Normalizer(S)
        nz.update(np.random.default_rng(1).normal(0.0, 3.0, (4000, S)))       # std ~ 3
        _, gp_theirs, _, _ = their_loss(theirs, a, b, c, d, normalizer=nz)
        mean = torch.as_tensor(np.tile(nz.mean, 2), dtype=torch.float32)
        std = torch.sqrt(torch.as_tensor(np.tile(nz.var + nz.epsilon, 2), dtype=torch.float32))
        with torch.no_grad():
            ours.norm._mean.copy_(mean[None]); ours.norm._std.copy_(std[None])
        _, st = ours.loss(torch.cat([a, b], -1), torch.cat([c, d], -1))
        xn = ((torch.cat([a, b], -1) - mean) / std).requires_grad_(True)
        g, = torch.autograd.grad(theirs(xn).sum(), xn)
        self.assertAlmostEqual(st["grad_pen"], g.pow(2).sum(-1).mean().item(), places=4)     # ours: normalized
        ratio = gp_theirs.item() / (10 * st["grad_pen"])
        print(f"\n  GP theirs (raw input) / ours (normalized input), data std ~3: {ratio:.3f}")
        self.assertNotAlmostEqual(ratio, 1.0, places=1)


    def test_their_normalizer_is_updated_with_normalized_states(self):
        """Quirk in amp_ppo.py:222-227 + 254-256: policy_state / expert_state are overwritten by their normalized
        versions, then fed to amp_normalizer.update. The running statistics therefore drift towards those of
        normalized data (mean 0, var 1), not of the raw states. Reproduced with their Normalizer."""
        rng = np.random.default_rng(2)
        raw = lambda: rng.normal(3.0, 2.0, (4096, S))
        nz = Normalizer(S)
        nz.update(raw())                                                    # a correct first update
        for _ in range(50):                                                 # what AMPPPO.update does afterwards
            normed = nz.normalize_torch(torch.as_tensor(raw(), dtype=torch.float32), "cpu").numpy()
            nz.update(normed)
        print(f"\n  their running mean / std after 50 updates on N(3, 2) data: {nz.mean.mean():.2f} / "
              f"{np.sqrt(nz.var).mean():.2f}")
        self.assertLess(nz.mean.mean(), 2.0)                                # true mean 3, true std 2


if __name__ == "__main__":
    unittest.main()
