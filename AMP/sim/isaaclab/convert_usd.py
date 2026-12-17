"""One-time G1 MJCF -> USD conversion with Kit (headless), for AMP's own asset cfg. Run once per machine.

  python -m AMP.sim.isaaclab.convert_usd

Why (found in the first smoke test, 2026-12-15): the env runs kitless (Newton/MJWarp), but the Isaac Sim 6.2 pip
wheels ship the MJCF importer only as a Kit extension (`isaacsim.asset.importer.mjcf`), so a kitless spawn fails with
"No module named 'isaacsim.asset'". Isaac Lab caches the converted USD in `AMP/outputs/isaaclab/usd/`, keyed by a
hash of the spawn cfg (which includes `spawn_path`, filled in at spawn time, so it is set here to env_0's value);
after this one Kit run every kitless run reuses the cache. Same mechanism as ReActor's converter, but AMP's own
cache from the pinned MJCF, so it does not depend on ReActor's.
"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

from isaaclab.sim.converters import MjcfConverter  # noqa: E402  (Kit must be up first)

from AMP.sim.isaaclab.g1 import g1_cfg  # noqa: E402

spawn = g1_cfg().spawn
spawn.spawn_path = "/World/envs/env_0/Robot"          # must match the runtime value, it is part of the cache hash
print("USD:", MjcfConverter(spawn).usd_path)
app.close()
