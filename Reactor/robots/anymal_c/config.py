"""ANYmal C (Menagerie MJCF) for retargeting human motion (ADR 0013). No simulator imports.
Stand-in for the paper's ANYmal D (50 kg, 12 DoF); correspondences as in paper Fig. 4: the robot stands upright on
its hind legs, base = trunk, hind legs = legs, front legs = arms.
"""
import math

LEGS = ["LF", "RF", "LH", "RH"]                              # left/right, front/hind
JOINTS = [f"{leg}_{j}" for leg in LEGS for j in ("HAA", "HFE", "KFE")]   # actuator order of anymal_c.xml

# (SMPL joint index, ANYmal body). SMPL joint j's frame is the bone that starts at j (thigh = hip joint, ...).
# The body frames sit at the proximal joint (THIGH at the hip, SHANK at the knee). No foot body: the foot is the
# sphere at the end of the shank (FOOT_POINT). No chest/head/hand pairs.
PAIRS = [
    (0, "base"),
    (1, "LH_THIGH"), (4, "LH_SHANK"),
    (2, "RH_THIGH"), (5, "RH_SHANK"),
    (16, "LF_THIGH"), (18, "LF_SHANK"),
    (17, "RF_THIGH"), (19, "RF_SHANK"),
]
FEET = [2, 4]                                                 # hind shanks: their foot spheres touch the floor
FOOT_POINT = True
TORSO = 0                                                     # no separate trunk pair: the base ends an episode
MASS = 44.97

# Nominal configuration (SMPL T-pose counterpart). Base pitched -90 deg: local +x (front end) up, belly forward (+x).
ROOT_QUAT = (math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0)     # wxyz
# Hind legs straight down, front legs straight down along the body (HFE = +pi/2 for all four; found numerically).
TPOSE = {f"{leg}_HFE": math.pi / 2 for leg in LEGS}
ROOT_HEIGHT = 0.99                                            # base z with the hind foot spheres (r = 0.03) on z = 0
# The front legs cannot spread sideways when they hang down (HAA then turns about the vertical; its range is
# -0.72..0.49 rad anyway). The human T-pose has the arms out, so for the calibration only, the front legs are
# rotated about the forward axis around their hip, +-90 deg: the frames a T-pose arm would have. Arms hanging down
# then map exactly onto front legs hanging down, and arm swing onto HFE, with no twist offset.
VIRTUAL = {"LF_THIGH": ("LF_THIGH", math.pi / 2), "LF_SHANK": ("LF_THIGH", math.pi / 2),
           "RF_THIGH": ("RF_THIGH", -math.pi / 2), "RF_SHANK": ("RF_THIGH", -math.pi / 2)}
STAND = dict(TPOSE)                                           # actions are offsets from the upright pose

# Four-legged standing pose (setup check only, check_anymal.py): Isaac Lab's ANYMAL_C_CFG init.
STAND4 = {f"{leg}_{j}": q * (1 if leg[1] == "F" or j == "HAA" else -1)
          for leg in LEGS for j, q in (("HAA", 0.0), ("HFE", 0.4), ("KFE", -0.8))}
STAND4_HEIGHT = 0.535
