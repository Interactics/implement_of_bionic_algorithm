"""Mac-side check of the Isaac Lab port (no Isaac Lab needed): isaaclab is stubbed, the env's torch math is compared
with the MuJoCo env on the same states (observation 391, sim frames, frame lookup, RSI start conversion, set_params).

  PYTHONPATH=. .venv/bin/python Reactor/sim/isaaclab/check_port.py
"""
import sys, types
import numpy as np, torch, mujoco

def stub(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
class AnyMeta(type):
    def __getattr__(cls, k): return Any
class Any(metaclass=AnyMeta):
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return Any()
    def __getattr__(self, k): return Any()
stub("isaaclab"); stub("isaaclab.sim", MjcfFileCfg=Any, RigidBodyMaterialCfg=Any); sys.modules["isaaclab"].sim = sys.modules["isaaclab.sim"]
sys.modules["isaaclab.sim"].SimulationCfg = Any
class Cfg:
    def __init__(self, **k): self.__dict__.update(k)
stub("isaaclab.envs", DirectRLEnv=object, DirectRLEnvCfg=Cfg)
stub("isaaclab.scene", InteractiveSceneCfg=Cfg)
stub("isaaclab.terrains", TerrainImporterCfg=Any)
stub("isaaclab.utils", configclass=lambda c: c)
stub("isaaclab.actuators", ImplicitActuatorCfg=Any)
stub("isaaclab.assets", ArticulationCfg=Any)
stub("isaaclab_newton"); stub("isaaclab_newton.physics", MJWarpSolverCfg=Any, NewtonCfg=Any)

from Reactor.sim.isaaclab import g1_tracking_env as ie
from Reactor.sim.mujoco.tracking_env import G1TrackingEnv as MacEnv
from Reactor.train import clip_path

N = 4
mac = MacEnv([clip_path("07_01"), clip_path("02_01")], num_envs=N)
rng = np.random.default_rng(0)
for _ in range(5):
    mac.step(torch.as_tensor(rng.normal(0, 0.3, (N, mac.num_actions)), dtype=torch.float32))
assert (mac.episode_length_buf > 0).all()
for d in mac.datas:   # MuJoCo xpos/xmat lag qpos by one substep after mj_step; refresh so both sides see one state
    mujoco.mj_forward(mac.model, d)

# quaternion convention
q = rng.normal(size=4); q /= np.linalg.norm(q)       # wxyz
Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q)
Rt = ie.quat_xyzw_to_mat(torch.tensor([q[1], q[2], q[3], q[0]])).numpy()
assert np.allclose(Rt.ravel(), Rm, atol=1e-6), "quat_xyzw_to_mat"

class P:  # ProxyArray stand-in
    def __init__(self, x): self.torch = torch.as_tensor(np.asarray(x), dtype=torch.float32)

e = ie.G1TrackingEnv.__new__(ie.G1TrackingEnv)
e.mj_model, e.mj_data = mac.model, mujoco.MjData(mac.model)
e.device, e.num_envs = "cpu", N
e.paper, e.n_psi = False, 0                           # RSI start, psi = 1: the MuJoCo env has no psi phase (ADR 0010)
e.batch_rng = np.random.default_rng(0)                # ADR 0012
e.R0T = torch.eye(3)                                   # ADR 0013: G1 nominal root orientation is the identity
e.clips = [dict(c) for c in mac.clips]
e.T = torch.tensor([c["T"] for c in e.clips]); e.fps = torch.tensor([c["fps"] for c in e.clips], dtype=torch.float32)
e.Tmax = int(e.T.max())
e._upload_reference(); e._upload_starts()
perm = torch.randperm(29)                             # pretend Isaac Lab orders joints differently
e.mj2il = perm; e.il2mj = torch.argsort(perm)
e.q_stand = torch.tensor(mac.q_stand, dtype=torch.float32)
e.clip_id = torch.as_tensor(mac.clip_id); e.t0 = torch.as_tensor(mac.t0, dtype=torch.float32)
e.episode_length_buf = mac.episode_length_buf.clone()
e.a1 = torch.as_tensor(mac.a1, dtype=torch.float32); e.a2 = torch.as_tensor(mac.a2, dtype=torch.float32)
origins = torch.as_tensor(rng.normal(0, 5, (N, 3)), dtype=torch.float32); origins[:, 2] = 0
e.scene = types.SimpleNamespace(env_origins=origins)
qm = np.array([d.qpos[7:] for d in mac.datas]); qdm = np.array([d.qvel[6:] for d in mac.datas])
pel = mac.pelvis
quat_xyzw = np.array([[d.qpos[4], d.qpos[5], d.qpos[6], d.qpos[3]] for d in mac.datas])
Rp = np.array([d.xmat[pel].reshape(3, 3) for d in mac.datas])
data = types.SimpleNamespace(
    root_link_pos_w=P(np.array([d.qpos[:3] for d in mac.datas]) + origins.numpy()),
    root_link_quat_w=P(quat_xyzw),
    root_link_lin_vel_w=P(np.array([d.qvel[:3] for d in mac.datas])),
    root_link_ang_vel_b=P(np.array([d.qvel[3:6] for d in mac.datas])),
    root_link_ang_vel_w=P(np.einsum("nij,nj->ni", Rp, np.array([d.qvel[3:6] for d in mac.datas]))),
    joint_pos=P(qm[:, e.il2mj.numpy()]), joint_vel=P(qdm[:, e.il2mj.numpy()]),
    body_link_pos_w=P(np.array([d.xpos for d in mac.datas]) + origins.numpy()[:, None]),
    body_link_quat_w=P(np.array([[[d.xquat[b][1], d.xquat[b][2], d.xquat[b][3], d.xquat[b][0]]
                                  for b in range(mac.model.nbody)] for d in mac.datas])))
e.robot = types.SimpleNamespace(data=data)
e.bodies = torch.as_tensor(mac.bodies)

o_mac = mac._observe()["policy"]
o_il = e._get_observations()["policy"]
assert o_il.shape == o_mac.shape == (N, ie.OBS_DIM), (o_il.shape, o_mac.shape)
err = (o_il - o_mac).abs().max(0).values
assert err.max() < 1e-4, f"obs mismatch at dims {torch.nonzero(err > 1e-4).ravel().tolist()} max {err.max()}"

# sim frames and reference lookup used by reward/termination
sx, sR = e._sim_state()
assert torch.allclose(sx, torch.as_tensor(np.array([d.xpos[mac.bodies] for d in mac.datas]), dtype=torch.float32), atol=1e-5)
assert torch.allclose(sR, torch.as_tensor(np.array([d.xmat[mac.bodies].reshape(-1, 3, 3) for d in mac.datas]), dtype=torch.float32), atol=1e-5)
f = e._frame(e.episode_length_buf)
assert all(f[i].item() == mac._frame(i, mac.episode_length_buf[i].item()) for i in range(N))

# RSI start: Isaac root pose/velocity tensors reproduce the MuJoCo qpos/qvel
k, t = 1, 7
c = mac.clips[k]
Rq = ie.quat_xyzw_to_mat(e.s_root[k, t, 3:]).numpy()
R0 = np.zeros(9); mujoco.mju_quat2Mat(R0, c["Q"][t, 3:7])
assert np.allclose(Rq.ravel(), R0, atol=1e-5) and np.allclose(e.s_root[k, t, :3], c["Q"][t, :3], atol=1e-5)
assert np.allclose(e.s_vel[k, t, 3:], R0.reshape(3, 3) @ c["Qd"][t, 3:6], atol=1e-3)
assert np.allclose(e.s_q[k, t], c["Q"][t, 7:], atol=1e-5) and np.allclose(e.s_qd[k, t], c["Qd"][t, 6:], atol=1e-3)
# set_params path re-uploads g
p = {key: v for key, v in e.clips and __import__("Reactor.core.reference", fromlist=["x"]).zero_params(14).items()}
p["z"] = 0.05; e.set_params(p)
assert torch.allclose(e.gx[0, 0, :, 2] - 0.05, torch.as_tensor(mac.clips[0]["g"]["x"][0, :, 2], dtype=torch.float32), atol=1e-5)
# S3 batch: same D -> same arrays as the MuJoCo env's take_batch (input of upper.gradient)
e.cfg = types.SimpleNamespace(max_batch=10 ** 6)
ks, fs = torch.tensor([0, 1, 1]), torch.tensor([3, 8, 20])
e.D = [(ks, fs, sx[:3], sR[:3])]
mac.D = [(int(k), int(f), sx[i].double().numpy(), sR[i].double().numpy()) for i, (k, f) in enumerate(zip(ks, fs))]
for a, b in zip(e.take_batch(), mac.take_batch()):
    assert np.allclose(a, b, atol=1e-5), "take_batch"
print("isaaclab env math matches MuJoCo env: obs", tuple(o_il.shape), "max diff", f"{err.max():.2e}")
