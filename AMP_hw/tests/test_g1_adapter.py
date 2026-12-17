"""CPU tests for the G1 adapter (AMP_hw/g1): a fake env with our G1AmpEnv's attributes and step semantics, then the
authors' runner (verbatim) for two iterations on it.

  CUDA_VISIBLE_DEVICES= python -m unittest AMP_hw.tests.test_g1_adapter -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from AMP_hw.g1 import runner as hw_runner        # registers the G1 loader first
from AMP_hw.g1.adapter import NUM_OBS, NUM_PRIV, TheirG1Env, their_obs

WALK = Path(__file__).resolve().parents[2] / "AMP/outputs/motions/walk.npz"


class FakeG1Env:
    """Mimics AMP/sim/isaaclab/g1_amp_env.py: scale 0.5 actions clamped to +-5, amp_s_next = features after the
    physics step before resets, amp_s = features after resets, r_g from the env, time-outs at max_episode_length."""

    def __init__(self, n=8, seed=0, p_fall=0.2):
        self.g = torch.Generator().manual_seed(seed)
        self.device, self.num_envs, self.step_dt, self.max_episode_length = "cpu", n, 0.02, 5
        self.ctrl_lo, self.ctrl_hi = -torch.ones(29) * 2, torch.ones(29) * 2
        self.q_stand = torch.linspace(-0.3, 0.3, 29)
        self.cmd = torch.rand(n, 3, generator=self.g)
        self.actions = torch.zeros(n, 29)
        self.amp_s = self._feat(n)
        self.amp_s_next = self.amp_s.clone()
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.p_fall, self.received = p_fall, []

    def _feat(self, n):
        return torch.randn(n, 80, generator=self.g)

    def reset(self):
        self.amp_s = self._feat(self.num_envs)
        self.episode_length_buf[:] = 0
        return {"policy": torch.zeros(self.num_envs, 96)}, {}

    def step(self, a):
        self.received.append(a.clone())
        self.actions = a.clamp(-5, 5)
        self.episode_length_buf += 1
        self.amp_s_next = self._feat(self.num_envs)
        terminated = torch.rand(self.num_envs, generator=self.g) < self.p_fall
        truncated = (self.episode_length_buf >= self.max_episode_length) & ~terminated
        done = terminated | truncated
        self.amp_s = self.amp_s_next.clone()
        self.amp_s[done] = self._feat(int(done.sum())) + 100.0       # reset states are clearly different
        self.episode_length_buf[done] = 0
        rew = torch.rand(self.num_envs, generator=self.g) * 2
        return {"policy": None}, rew, terminated, truncated, {"log": {"/task/r_g": rew.mean()}}


class TestAdapter(unittest.TestCase):
    def test_obs_layout_and_scales(self):
        feat = torch.zeros(2, 80)
        feat[:, 0:29] = 1.0; feat[:, 29:58] = 10.0; feat[:, 58:61] = 0.5; feat[:, 61:64] = 4.0
        feat[:, 77:80] = torch.tensor([0, 0, -1.0])
        cmd = torch.tensor([[1.0, 0.2, -0.8]] * 2)
        a = torch.full((2, 29), 0.3)
        actor, critic = their_obs(feat, cmd, torch.full((29,), 0.25), a)
        self.assertEqual((actor.shape[1], critic.shape[1]), (NUM_OBS, NUM_PRIV))
        self.assertTrue(torch.allclose(actor[0, :3], torch.tensor([0, 0, -1.0])))
        self.assertTrue(torch.allclose(actor[0, 3:6], torch.tensor([2.0, 0.4, -0.2])))      # cmd * (2, 2, .25)
        self.assertTrue(torch.allclose(actor[0, 6:35], torch.full((29,), 0.75)))            # q - q_stand
        self.assertTrue(torch.allclose(actor[0, 35:64], torch.full((29,), 0.5)))            # 0.05 qd
        self.assertTrue(torch.allclose(actor[0, 64:93], a[0]))
        self.assertTrue(torch.allclose(critic[0, :6], torch.tensor([1.0, 1, 1, 1, 1, 1])))   # 2 v_b, 0.25 w_b
        self.assertTrue(torch.equal(critic[:, 6:], actor))

    def test_action_scale_is_theirs(self):
        env = FakeG1Env()
        w = TheirG1Env(env)
        w.reset()
        a = torch.linspace(-12, 12, 29).repeat(8, 1)
        obs, *_ = w.step(a)
        self.assertTrue(torch.allclose(env.received[-1], 0.5 * a))           # our env: q* = q_stand + 0.5 (a/2)
        applied = env.q_stand + 0.5 * env.actions                            # = q_stand + 0.25 a  (|a| <= 10)
        inside = a[0].abs() <= 10
        self.assertTrue(torch.allclose(applied[0, inside], env.q_stand[inside] + 0.25 * a[0, inside]))
        self.assertTrue(torch.allclose(obs[0, 64:93], a[0].clamp(-10, 10)))  # last action in their units
        w.step(torch.full((8, 29), 1e4))
        self.assertTrue(torch.all(env.received[-1] == 50.0))                 # their clip 100, times 0.5

    def test_terminal_amp_states_across_resets(self):
        env = FakeG1Env(p_fall=0.3)
        w = TheirG1Env(env)
        w.reset()
        seen = 0
        for _ in range(12):
            s_before = w.get_amp_observations().clone()
            obs, priv, rew, dones, infos, ids, term = w.step(torch.zeros(8, 29))
            self.assertEqual(dones.dtype, torch.long)
            self.assertTrue(torch.equal(ids, dones.nonzero().flatten()))
            self.assertTrue(torch.equal(term, env.amp_s_next[ids]))          # real s' before reset
            nxt = w.get_amp_observations()
            self.assertTrue(torch.all(nxt[ids] > 50))                        # after reset: the new state
            # what their runner builds and stores: (s, s' with terminal states) == (s, our amp_s_next)
            with_term = nxt.clone(); with_term[ids] = term
            self.assertTrue(torch.equal(with_term, env.amp_s_next))
            self.assertFalse(torch.equal(s_before, nxt))
            self.assertTrue(torch.all(dones[infos["time_outs"]] == 1))       # time-outs are dones (bootstrapped)
            seen += len(ids)
        self.assertGreater(seen, 0)

    def test_reward_lerp_numbers(self):
        torch.manual_seed(0)
        cfg = hw_runner.train_cfg(WALK)
        from AMP_hw.amp_rsl_rl.algorithms.amp_discriminator import AMPDiscriminator
        d = AMPDiscriminator(160, cfg["runner"]["amp_reward_coef"], cfg["runner"]["amp_discr_hidden_dims"], "cpu",
                             cfg["runner"]["amp_task_reward_lerp"])
        s, s2, r_g = torch.randn(16, 80), torch.randn(16, 80), torch.rand(16) * 2
        r, dd = d.predict_amp_reward(s, s2, r_g)
        r_s = torch.clamp(1 - 0.25 * (dd.squeeze(-1) - 1) ** 2, min=0)
        self.assertTrue(torch.allclose(r, 0.7 * 2.0 * r_s + 0.3 * r_g, atol=1e-6))
        self.assertLessEqual(r.max().item(), 0.7 * 2 + 0.3 * 2 + 1e-6)       # both terms max 2 -> r <= 2


@unittest.skipUnless(WALK.exists(), "AMP motion file not exported")
class TestTheirRunnerOnFakeEnv(unittest.TestCase):
    def test_two_iterations(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            torch.manual_seed(0)
            env = TheirG1Env(FakeG1Env(n=8))
            r = hw_runner.AMPOnPolicyRunner(env, hw_runner.train_cfg(WALK, num_steps=4, save_interval=1),
                                            log_dir=str(tmp), device="cpu")
            mean0 = r.alg.amp_normalizer.mean.copy()
            from AMP_hw.g1 import style_log
            st = style_log.install(r)
            r.learn(2, init_at_random_ep_len=True)
            self.assertEqual(st["calls"], 2 * 4)
            from AMP.viz import scalars
            sc = scalars(tmp)
            self.assertEqual(list(sc["AMP_hw/r_style"][0]), [0, 1])
            self.assertTrue(0 <= sc["AMP_hw/r_style"][1].min() <= sc["AMP_hw/r_style"][1].max() <= 1)
            self.assertTrue((tmp / "model_2.pt").exists())
            self.assertFalse((r.alg.amp_normalizer.mean == mean0).all())
            self.assertEqual(r.alg.amp_storage.num_samples, 2 * 4 * 8)
            groups = {g["name"]: g.get("weight_decay", 0) for g in r.alg.optimizer.param_groups}
            self.assertEqual(groups, {"actor_critic": 0, "amp_trunk": 10e-4, "amp_head": 10e-2})
            self.assertTrue(torch.all(r.alg.actor_critic.std >= r.alg.min_std - 1e-6))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
