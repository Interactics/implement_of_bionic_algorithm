"""The robot this process works with (ADR 0013): `REACTOR_ROBOT=g1` (default) or `anymal_c` in the environment.

Everything robot-specific that the simulators, IK and evaluation need comes from here; nothing else imports
`Reactor.robots.<name>.config`. Optional config entries have G1 defaults, so `robots/g1/config.py` is unchanged.
"""
import importlib
import os

from Reactor.core.motion import WS

NAME = os.environ.get("REACTOR_ROBOT", "g1")
_c = importlib.import_module(f"Reactor.robots.{NAME}.config")

PAIRS, FEET = _c.PAIRS, _c.FEET                       # (source joint, target body) pairs; pair indices of the feet
ROOT_HEIGHT = _c.ROOT_HEIGHT                          # root body height in the nominal pose, feet on the floor [m]
TPOSE = _c.TPOSE                                      # nominal joint angles (others 0): calibration and paper init
ROOT_QUAT = getattr(_c, "ROOT_QUAT", (1.0, 0.0, 0.0, 0.0))   # nominal root orientation, wxyz
VIRTUAL = getattr(_c, "VIRTUAL", {})                  # body -> (pivot body, world-x angle): nominal-only rotation
FOOT_POINT = getattr(_c, "FOOT_POINT", False)         # True: foot = sphere geom on the foot pair's body, not its frame
MASS = getattr(_c, "MASS", 33.3)                      # [kg] wrench scale and force percentages
TORSO = getattr(_c, "TORSO", 1)                       # pair index whose error ends an episode
STAND = getattr(_c, "STAND", None)                    # joint dict the actions are centred on; None: keyframe "stand"
XML = WS / f"Reactor/robots/{NAME}/scene.xml"
MJCF = WS / f"Reactor/robots/{NAME}/{NAME}.xml"
SUFFIX = "" if NAME == "g1" else f"_{NAME}"           # output folders of other robots: s1b_ik_<name>, usd_<name>
