"""G1 retargeting config: sparse source-target body pairs and the nominal pose (paper Sec. 5). No simulator imports.

Pairing rule: SMPL joint j's frame is the bone that starts at j, so it pairs with the G1 link that carries that
segment after all its joints (thigh = hip_yaw_link, hand = wrist_yaw_link, ...). Frame origins don't have to
coincide: the nominal transform (eq. 8) absorbs the offset. G1 has no neck/head joints, so SMPL neck/head are unpaired.
"""
# (SMPL joint index, G1 body). Index 0 is the root pair.
PAIRS = [
    (0, "pelvis"),
    (9, "torso_link"),  # spine3: the chest segment
    (1, "left_hip_yaw_link"), (4, "left_knee_link"), (7, "left_ankle_roll_link"),
    (2, "right_hip_yaw_link"), (5, "right_knee_link"), (8, "right_ankle_roll_link"),
    (16, "left_shoulder_yaw_link"), (18, "left_elbow_link"), (20, "left_wrist_yaw_link"),
    (17, "right_shoulder_yaw_link"), (19, "right_elbow_link"), (21, "right_wrist_yaw_link"),
]
FEET = [4, 7]  # pair indices of the ankle_roll links (used for z_nom and contact metrics)

# Nominal pose = T-pose, to match SMPL's rest pose. At zero the G1 elbow is bent 90 deg; 1.432 rad makes the
# arm straight (found by search, cos(upper arm, forearm) = 0.9997). Shoulder roll +-pi/2 lifts the arms sideways.
TPOSE = {
    "left_shoulder_roll_joint": 1.5708, "right_shoulder_roll_joint": -1.5708,
    "left_elbow_joint": 1.432, "right_elbow_joint": 1.432,
}
ROOT_HEIGHT = 0.793  # pelvis height of g1.xml's body pos with feet on the floor
