"""CPU unit tests for AMP (no Isaac Sim, no GPU).  CUDA_VISIBLE_DEVICES= python -m unittest AMP.tests.test_cpu -v"""
import json
import math
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import mujoco
import numpy as np
import torch

from AMP.core import reward as rw
from AMP.core.discriminator import Discriminator
from AMP.core.features import (DIM, quat_mul_wxyz, quat_wxyz_to_mat, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz,
                               state_features)
from AMP.core.motion_lib import MotionLib
from AMP.core.replay import ReplayBuffer
from AMP.data import export as ex
from AMP.third_party import pin

torch.manual_seed(0)
ROOT = Path(__file__).resolve().parents[2]


class TestDiscriminator(unittest.TestCase):
    def test_loss_terms_and_gradient_penalty(self):
        D = Discriminator(4, hidden=(8,), w_gp=10.0)
        # make D linear in the normalized input: D(x) = w . x + b  ->  ||grad||^2 = ||w||^2 exactly
        D.net = torch.nn.Linear(4, 1)
        D.eval()                                         # no normalizer update: norm is the identity at init
        ref, pol = torch.randn(64, 4), torch.randn(64, 4)
        loss, s = D.loss(ref, pol)
        w = D.net.weight.detach()
        self.assertAlmostEqual(s["grad_pen"], float((w ** 2).sum()), places=5)
        d_ref, d_pol = D(ref), D(pol)
        expect = ((d_ref - 1) ** 2).mean() + ((d_pol + 1) ** 2).mean() + 5.0 * (w ** 2).sum()
        self.assertAlmostEqual(loss.item(), expect.item(), places=4)

    def test_training_separates_reference_from_policy(self):
        D = Discriminator(6, hidden=(64, 32))
        opt = torch.optim.Adam(D.parameters(), lr=1e-3)
        for _ in range(300):
            ref, pol = torch.randn(256, 6) + 2.0, torch.randn(256, 6) - 2.0
            loss, _ = D.loss(ref, pol)
            opt.zero_grad(); loss.backward(); opt.step()
        r_ref = D.style_reward(torch.randn(512, 6) + 2.0).mean()
        r_pol = D.style_reward(torch.randn(512, 6) - 2.0).mean()
        self.assertGreater(r_ref, 0.8)
        self.assertLess(r_pol, 0.3)

    def test_style_reward_bounds(self):
        D = Discriminator(5)
        for scale in (0.1, 10.0, 1e3):
            r = D.style_reward(torch.randn(1000, 5) * scale)
            self.assertTrue(((r >= 0) & (r <= 1)).all())
        # the formula itself: D = 1 -> 1, D = -1 -> 0, D = 3 -> 0
        f = lambda d: (1 - 0.25 * (torch.tensor(d) - 1) ** 2).clamp(min=0)
        self.assertEqual(f(1.0), 1.0); self.assertEqual(f(-1.0), 0.0); self.assertEqual(f(3.0), 0.0)


class TestReward(unittest.TestCase):
    def test_task_reward(self):
        cmd = torch.tensor([[1.0, 0.0, 0.5]])
        perfect = rw.task_reward(cmd, torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 0.5]]))
        self.assertAlmostEqual(perfect.item(), rw.W_V + rw.W_W, places=6)
        bad = rw.task_reward(cmd, torch.tensor([[-1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, -0.5]]))
        self.assertLess(bad.item(), 0.01)
        r = rw.task_reward(torch.randn(500, 3), torch.randn(500, 3), torch.randn(500, 3))
        self.assertTrue(((r >= 0) & (r <= rw.W_V + rw.W_W)).all())

    def test_mix(self):
        self.assertAlmostEqual(rw.mix(torch.tensor(1.0), torch.tensor(1.0)).item(), 1.0, places=6)
        self.assertAlmostEqual(rw.mix(torch.tensor(2.0), torch.tensor(0.0)).item(), 0.7, places=6)


class TestReplay(unittest.TestCase):
    def test_fifo_wraparound(self):
        B = ReplayBuffer(2, size=5)
        B.insert(torch.arange(6.0).repeat(2, 1).T[:3])     # rows 0,1,2
        self.assertEqual(len(B), 3)
        B.insert(torch.arange(3.0, 7.0).repeat(2, 1).T)    # rows 3..6 -> oldest overwritten
        self.assertEqual(len(B), 5)
        self.assertEqual(sorted(B.data[:, 0].tolist()), [2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertTrue(set(B.sample(100)[:, 0].tolist()) <= {2.0, 3.0, 4.0, 5.0, 6.0})
        B.insert(torch.arange(10.0, 20.0).repeat(2, 1).T)  # more than the size: only the newest fit
        self.assertEqual(sorted(B.data[:, 0].tolist()), [15.0, 16.0, 17.0, 18.0, 19.0])

    def test_empty(self):
        with self.assertRaises(RuntimeError):
            ReplayBuffer(3, 10).sample(1)


class TestFeatures(unittest.TestCase):
    def test_identity_pose(self):
        N = 3
        f = state_features(torch.tensor([[0, 0, 0.8]] * N), torch.eye(3).repeat(N, 1, 1), torch.tensor([[1.0, 0, 0]] * N),
                           torch.zeros(N, 3), torch.zeros(N, 29), torch.zeros(N, 29), torch.zeros(N, 4, 3))
        self.assertEqual(f.shape, (N, DIM))
        self.assertTrue(torch.allclose(f[0, 58:61], torch.tensor([1.0, 0, 0])))
        self.assertAlmostEqual(f[0, 76].item(), 0.8, places=6)
        self.assertTrue(torch.allclose(f[0, 77:80], torch.tensor([0, 0, -1.0])))

    def test_heading_invariance(self):
        """Rotating the whole robot about z leaves every feature except none unchanged (all base-frame)."""
        g = torch.Generator().manual_seed(1)
        N = 4
        q = torch.randn(N, 4, generator=g); q = q / q.norm(dim=-1, keepdim=True)
        R = quat_wxyz_to_mat(q)
        args = [torch.randn(N, 3, generator=g), R, torch.randn(N, 3, generator=g), torch.randn(N, 3, generator=g),
                torch.randn(N, 29, generator=g), torch.randn(N, 29, generator=g), torch.randn(N, 4, 3, generator=g)]
        a = 0.7
        Rz = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        rot = [Rz @ args[0][..., None], Rz @ args[1], Rz @ args[2][..., None], Rz @ args[3][..., None]]
        args2 = [rot[0][..., 0], rot[1], rot[2][..., 0], rot[3][..., 0], args[4], args[5],
                 torch.einsum("ij,nej->nei", Rz, args[6])]
        self.assertTrue(torch.allclose(state_features(*args), state_features(*args2), atol=1e-5))


class TestConventions(unittest.TestCase):
    """Audit 2026-12-16: conventions the Isaac env relies on, checked on CPU against MuJoCo."""

    def _quats(self, n=8, seed=3):
        q = torch.randn(n, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        return q / q.norm(dim=-1, keepdim=True)

    def test_quat_to_mat_matches_mujoco(self):
        for q in self._quats():
            m = np.zeros(9); mujoco.mju_quat2Mat(m, q.numpy())
            self.assertTrue(np.allclose(quat_wxyz_to_mat(q).numpy(), m.reshape(3, 3), atol=1e-12))

    def test_xyzw_wxyz_round_trip(self):
        q = self._quats()
        xyzw = torch.cat([q[:, 1:], q[:, :1]], -1)              # Isaac Lab 3.0 layout, built by hand
        self.assertTrue(torch.equal(quat_xyzw_to_wxyz(xyzw), q))
        self.assertTrue(torch.equal(quat_wxyz_to_xyzw(q), xyzw))

    def test_quat_mul_matches_mujoco_and_rsi_heading(self):
        a, b = self._quats(seed=4), self._quats(seed=5)
        for x, y, ab in zip(a, b, quat_mul_wxyz(a, b)):
            r = np.zeros(4); mujoco.mju_mulQuat(r, x.numpy(), y.numpy())
            self.assertTrue(np.allclose(ab.numpy(), r, atol=1e-12))
        # RSI: pose quat_mul(qz, q) and velocities rotated by R(qz) describe the same rotated state
        self.assertTrue(torch.allclose(quat_wxyz_to_mat(quat_mul_wxyz(a, b)),
                                       quat_wxyz_to_mat(a) @ quat_wxyz_to_mat(b), atol=1e-12))

    def test_joint_index_maps_round_trip(self):
        """The env's maps: jid = find_joints(mujoco_names) gives Isaac index of each MuJoCo joint."""
        g = torch.Generator().manual_seed(0)
        mj2il = torch.randperm(29, generator=g)                  # stand-in for find_joints(..., preserve_order=True)
        il2mj = torch.argsort(mj2il)
        x_mj = torch.randn(4, 29, generator=g)
        x_il = torch.empty_like(x_mj); x_il[:, mj2il] = x_mj     # what the simulator holds
        self.assertTrue(torch.equal(x_mj[:, il2mj], x_il))       # write path: write_joint_state(q[:, il2mj])
        self.assertTrue(torch.equal(x_il[:, mj2il], x_mj))       # read path: joint_pos[:, mj2il]

    def test_control_step_equals_motion_dt(self):
        src = (ROOT / "AMP/sim/isaaclab/g1_amp_env.py").read_text()
        env_dt = float(src.split("\nDT = ")[1].split()[0])
        self.assertIn("decimation = 4", src)
        self.assertIn("SimulationCfg(dt=DT / 4", src)
        self.assertAlmostEqual(env_dt, ex.DT)
        walk = ROOT / "AMP/outputs/motions/walk.npz"
        if not walk.exists():
            self.skipTest("motion file not exported")
        self.assertAlmostEqual(MotionLib(walk).dt, env_dt, places=9)


class TestOptions(unittest.TestCase):
    """Audit 2026-12-16: options that switch to the authors' code; defaults must stay pilot 1."""

    def test_task_reward_forms(self):
        cmd = torch.tensor([[1.0, 0.0, 0.0]]); v = torch.tensor([[0.75, 0.0, 0.0]]); w = torch.zeros(1, 3)
        a = rw.task_reward(cmd, v, w)                                   # default = abs = pilot 1
        self.assertAlmostEqual(a.item(), 1.5 * math.exp(-1.0) + 0.5, places=5)
        q = rw.task_reward(cmd, v, w, form="squared")
        self.assertAlmostEqual(q.item(), 1.5 * math.exp(-0.0625 / 0.25) + 0.5, places=5)
        with self.assertRaises(ValueError):
            rw.task_reward(cmd, v, w, form="huber")

    def test_mix_style_coef_equal_maxima(self):
        self.assertAlmostEqual(rw.mix(torch.tensor(2.0), torch.tensor(1.0)).item(), 0.35 * 2 + 0.65, places=6)
        r = rw.mix(torch.tensor(2.0), torch.tensor(1.0), 0.35, 0.65, style_coef=2.0)
        self.assertAlmostEqual(r.item(), 0.35 * 2 + 0.65 * 2, places=6)

    def test_gp_forms(self):
        torch.manual_seed(0)
        ref, pol = torch.randn(64, 6), torch.randn(64, 6) + 1
        losses = {}
        for form in ("paper", "code"):
            torch.manual_seed(1)
            d = Discriminator(6, hidden=(16,), gp_form=form)
            d.eval()                                                     # same (initial) normalizer for both
            losses[form] = d.loss(ref, pol)[1]
        p, c = losses["paper"], losses["code"]
        self.assertAlmostEqual(p["loss"], p["loss_ref"] + p["loss_pol"] + 5 * p["grad_pen"], places=4)
        self.assertAlmostEqual(c["loss"], 0.5 * (c["loss_ref"] + c["loss_pol"]) + 10 * c["grad_pen"], places=4)
        self.assertAlmostEqual(p["grad_pen"], c["grad_pen"], places=6)
        with self.assertRaises(ValueError):
            Discriminator(6, gp_form="wgan")

    def test_activation_and_weight_decay_groups(self):
        d = Discriminator(6, hidden=(16, 8), activation="relu")
        self.assertIsInstance(d.net[1], torch.nn.ReLU)
        self.assertIsInstance(Discriminator(6).net[1], torch.nn.ELU)     # default = paper ELU
        g = d.param_groups(1e-3, 1e-1)
        self.assertEqual([x["weight_decay"] for x in g], [1e-3, 1e-1])
        self.assertEqual(sum(p.numel() for x in g for p in x["params"]), sum(p.numel() for p in d.net.parameters()))
        self.assertEqual(sum(p.numel() for p in g[1]["params"]), 8 + 1)  # output layer only
        self.assertEqual(set(d.state_dict()), set(Discriminator(6, hidden=(16, 8)).state_dict()))  # ckpts compatible

    def test_rsi_prob(self):
        from AMP.core.motion_lib import default_states, mix_rsi
        n = 2000
        ref = default_states(n, 0.5, torch.ones(29)); ref["q"] += 1.0; ref["frame"][:] = 7
        dft = default_states(n, 0.79, torch.zeros(29))
        self.assertIs(mix_rsi(ref, dft, 1.0), ref)                          # default: always the reference
        out = mix_rsi(ref, dft, 0.85, generator=torch.Generator().manual_seed(0))
        use = out["frame"] == 7
        self.assertTrue(0.82 < use.float().mean().item() < 0.88)
        self.assertTrue(torch.equal(out["q"][use], ref["q"][use]) and torch.equal(out["q"][~use], dft["q"][~use]))
        self.assertTrue(torch.all(out["root_pos"][~use, 2] == 0.79))
        self.assertTrue(torch.all(out["root_quat_wxyz"][~use, 0] == 1.0))

    def test_cli_defaults_are_pilot1_and_code_values_parse(self):
        import AMP.train as tr
        a = tr.parser().parse_args([])
        d = vars(a)
        expect = dict(init_std=1.0, entropy_coef=0.01, mini_batches=4, disc_lr=1e-4, disc_epochs=2,
                      disc_minibatches=4, disc_wd_trunk=0.0, disc_wd_head=0.0, disc_activation="elu",
                      gp_form="paper", task_reward="abs", task_sigma=0.25, w_task=0.35, w_style=0.65,
                      style_coef=1.0, rsi_prob=1.0)
        self.assertEqual({k: d[k] for k in expect}, expect)
        b = tr.parser().parse_args(["--disc-wd-trunk", "1e-3", "--disc-wd-head", "1e-1", "--gp-form", "code",
                                    "--disc-activation", "relu"])
        disc, opt = tr.build_disc(b, 160)
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [1e-3, 1e-1])
        self.assertEqual(disc.gp_form, "code")

        class Cfg: pass
        c = tr.apply_env_args(Cfg(), tr.parser().parse_args(["--task-reward", "squared", "--rsi-prob", "0.85"]))
        self.assertEqual((c.task_reward_form, c.task_sigma, c.rsi_prob), ("squared", 0.25, 0.85))


class TestExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data = ex.load_model()

    def test_resample_and_slerp(self):
        Q = np.zeros((121, 36)); Q[:, 3] = 1.0
        Q[:, 0] = np.linspace(0, 1, 121)                  # 1 m in 1 s at 120 fps
        R = ex.resample(Q, 120.0, 0.02)
        self.assertEqual(len(R), 51)
        self.assertTrue(np.allclose(R[:, 0], np.linspace(0, 1, 51)))
        q0, q1 = np.array([[1.0, 0, 0, 0]]), np.array([[math.cos(0.5), 0, 0, math.sin(0.5)]])   # 1 rad about z
        mid = ex.slerp(q0, q1, np.array([0.5]))
        self.assertTrue(np.allclose(mid, [[math.cos(0.25), 0, 0, math.sin(0.25)]]))

    def test_finite_difference_velocities(self):
        """Constant linear and yaw velocity, joint ramp -> exact velocities (world-frame angular velocity)."""
        T, dt = 30, 0.02
        t = np.arange(T) * dt
        Q = np.zeros((T, 36))
        Q[:, 0], Q[:, 2] = 0.8 * t, 0.79
        Q[:, 3], Q[:, 6] = np.cos(0.6 * t / 2), np.sin(0.6 * t / 2)     # yaw rate 0.6 rad/s
        Q[:, 7:] = 0.3 * t[:, None]
        V, _ = ex.velocities(self.model, Q, dt)
        self.assertTrue(np.allclose(V[:, 0], 0.8, atol=1e-6))
        self.assertTrue(np.allclose(V[:, 5], 0.6, atol=1e-6))
        self.assertTrue(np.allclose(V[:, 6:], 0.3, atol=1e-6))

    def test_export_shapes(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            p = ex.export(["07_01"], "t", out=tmp)
            z = np.load(p)
            F = len(z["qpos"])
            self.assertEqual(z["qpos"].shape, (F, 36)); self.assertEqual(z["qvel"].shape, (F, 35))
            self.assertEqual(z["ee"].shape, (F, 4, 3)); self.assertEqual(z["feat"].shape, (F, DIM))
            self.assertTrue(np.isfinite(z["feat"]).all())
            src = np.load(ex.WS / ex.SRC.format(clip="07_01"))
            self.assertEqual(F, len(ex.resample(src["qpos"], float(src["fps"]))))
            self.assertTrue(json.loads((tmp / "manifest.json").read_text())["07_01"]["sha256"])
            m = MotionLib(p)
            pairs = m.sample_pairs(32)
            self.assertEqual(pairs.shape, (32, 2 * DIM))
            s = m.sample_states(8)
            self.assertEqual(s["q"].shape, (8, 29))
            self.assertTrue(torch.allclose(s["root_quat_wxyz"].norm(dim=-1), torch.ones(8), atol=1e-5))
        finally:
            shutil.rmtree(tmp)

    def test_pairs_stay_in_one_clip(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            m = MotionLib(ex.export(["02_01", "07_01"], "t", out=tmp))
            last = int(np.load(tmp / "t.npz")["clip_len"][0]) - 1
            self.assertNotIn(last, m.valid.tolist())          # last frame of clip 0 never starts a pair
        finally:
            shutil.rmtree(tmp)


class TestPin(unittest.TestCase):
    def test_check_clean_then_detects_changes(self):
        ws, root = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        try:
            for src in [*pin.FILES.values(), *pin.DIRS.values(), *(s for s, _ in pin.FUNCTIONS.values())]:
                (ws / src).parent.mkdir(parents=True, exist_ok=True)
                s = pin.WS / src
                shutil.copytree(s, ws / src) if s.is_dir() else shutil.copyfile(s, ws / src)
            pin.pin(ws, root)
            self.assertFalse(any(pin.check(ws, root, warn=False).values()))
            (ws / "Reactor/core/metrics.py").write_text("# changed upstream\n")
            r = pin.check(ws, root, warn=False)
            self.assertEqual(r["upstream_changed"], ["Reactor/core/metrics.py"])
            (root / "g1/g1.xml").write_text("<edited/>")
            self.assertIn("g1/g1.xml", pin.check(ws, root, warn=False)["edited"])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                pin.check(ws, root, warn=True)
                self.assertTrue(w)
        finally:
            shutil.rmtree(ws); shutil.rmtree(root)

    def test_repo_pins_are_clean(self):
        r = pin.check(warn=False)
        self.assertEqual(r["edited"], [], r)


class TestEvalScore(unittest.TestCase):
    def test_score_runs_on_frozen_ik_clip(self):
        from AMP import eval as ev
        rows = ev.score([ex.OUT / "raw/07_01.npz"])
        r = rows[0]
        for k in ("ground_time", "self_time", "slide_cm_s", "float_cm", "contact_frac"):
            self.assertTrue(np.isfinite(r[k]), k)

    def test_contact_modes(self):
        from AMP import eval as ev
        gap = np.array([[0.0, 0.1]] * 10)
        xy = np.zeros((10, 2, 2)); xy[:, 0, 0] = np.arange(10) * 0.02      # left foot moves 1 m/s at 50 Hz
        self.assertTrue(ev.robot_contact(gap, xy, 50.0, "height")[:, 0].all())
        self.assertFalse(ev.robot_contact(gap, xy, 50.0, "height_speed")[:, 0].any())
        self.assertFalse(ev.robot_contact(gap, xy, 50.0, "height")[:, 1].any())


class _FakeEnv:
    """Stands in for the rsl_rl-wrapped Isaac env: fixed task reward, random amp_obs."""
    num_envs, num_actions, device, cfg, max_episode_length = 8, 29, "cpu", None, 100

    def __init__(self):
        self.episode_length_buf = torch.zeros(8)

    def get_observations(self):
        return {"policy": torch.zeros(8, 96)}

    def step(self, a):
        return self.get_observations(), torch.full((8,), 2.0), torch.zeros(8), {"amp_obs": torch.randn(8, 2 * DIM)}


class TestWrapperAndTraining(unittest.TestCase):
    def test_wrapper_mixes_and_stores(self):
        from AMP.amp_wrapper import AmpVecEnv
        D, B = Discriminator(2 * DIM), ReplayBuffer(2 * DIM, 100)
        env = AmpVecEnv(_FakeEnv(), D, B)
        _, r, _, ex_ = env.step(torch.zeros(8, 29))
        r_s = ex_["log"]["/amp/r_style"]
        self.assertTrue(torch.allclose(r.mean(), 0.35 * 2.0 + 0.65 * r_s, atol=1e-5))
        self.assertEqual(len(B), 8)
        self.assertEqual(env.max_episode_length, 100)

    def test_disc_update_lowers_loss(self):
        from AMP.train import disc_update
        tmp = Path(tempfile.mkdtemp())
        try:
            m = MotionLib(ex.export(["07_01"], "t", out=tmp))
            B = ReplayBuffer(2 * DIM, 10000)
            B.insert(torch.randn(4000, 2 * DIM) * 0.5)        # "policy" data far from the motion
            D = Discriminator(2 * DIM)
            opt = torch.optim.Adam(D.parameters(), lr=1e-4)
            first = disc_update(D, opt, m, B, 1024)
            for _ in range(20):
                last = disc_update(D, opt, m, B, 1024)
            self.assertLess(last["loss"], first["loss"])
            self.assertGreater(last["d_ref"], last["d_pol"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
