"""One-time G1 MJCF -> USD conversion with Kit (headless). Run once before check_asset / train on a new machine.

  python -m Reactor.sim.isaaclab.convert_usd

Why: the env runs kitless (Newton/MJWarp), but the Isaac Sim 6.2 pip wheels ship the MJCF importer only as a Kit
extension (`isaacsim.asset.importer.mjcf`), so a kitless spawn fails with "No module named 'isaacsim.asset'".
Isaac Lab caches the converted USD in `Reactor/outputs/isaaclab/usd/` keyed by a hash of the spawn cfg, so after this
one Kit run every kitless run reuses the cache. The hash includes `spawn_path`, which the scene fills in at spawn
time, so it is set here to the same value (env_0 of the env's scene).
"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

from isaaclab.sim.converters import MjcfConverter  # noqa: E402  (Kit must be up first)

from Reactor.sim.isaaclab.assets import g1_cfg  # noqa: E402

spawn = g1_cfg().spawn
spawn.spawn_path = "/World/envs/env_0/Robot"          # must match the runtime value, it is part of the cache hash
print("USD:", MjcfConverter(spawn).usd_path)
app.close()
