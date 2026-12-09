"""Spawn the Unitree G1 (29 DoF, MuJoCo Menagerie) and check that it stands.

  .venv/bin/python -m Reactor.sim.mujoco.spawn_g1           # print body tree, hold "stand" 3 s, save Reactor/outputs/s0_spawn/g1_*.png
  .venv/bin/python -m Reactor.sim.mujoco.spawn_g1 --view    # interactive viewer

The G1 actuators are position servos (kp 500 in g1.xml), so ctrl = joint setpoints.
Holding the "stand" keyframe without any balance controller should keep it upright on flat ground.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

REACTOR = Path(__file__).resolve().parents[2]
XML = REACTOR / "robots/g1/scene.xml"
OUT = REACTOR / "outputs/s0_spawn"

model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
mujoco.mj_forward(model, data)

# Body tree = the retargeting target (S1 maps SMPL joints onto these bodies).
print(f"nq={model.nq} nv={model.nv} nu={model.nu} bodies={model.nbody} "
      f"mass={model.body_subtreemass[1]:.1f} kg  timestep={model.opt.timestep * 1e3:.0f} ms")
for b in range(1, model.nbody):
    parent = model.body(model.body_parentid[b]).name
    joints = [model.joint(j).name for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b])]
    print(f"  {model.body(b).name:28s} <- {parent:28s} z={data.xpos[b][2]:.2f}  {joints}")

if "--view" in sys.argv:
    import mujoco.viewer
    mujoco.viewer.launch(model, data)
    sys.exit()

from PIL import Image

OUT.mkdir(parents=True, exist_ok=True)
cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0.7), 2.5, 140, -15
pelvis = model.body("pelvis").id
z0 = data.xpos[pelvis][2]
with mujoco.Renderer(model, 480, 640) as r:
    r.update_scene(data, cam)
    Image.fromarray(r.render()).save(OUT / "g1_spawn.png")
    while data.time < 3.0:  # ctrl stays at the keyframe setpoints
        mujoco.mj_step(model, data)
    r.update_scene(data, cam)
    Image.fromarray(r.render()).save(OUT / "g1_after_3s.png")

z, tilt = data.xpos[pelvis][2], np.degrees(np.arccos(np.clip(data.xmat[pelvis][8], -1, 1)))
print(f"pelvis z {z0:.3f} -> {z:.3f} m after 3 s, tilt {tilt:.1f} deg; images in {OUT}")
assert z > 0.6 and tilt < 15, "G1 did not stay standing"
