"""Nominal settings for an unloaded simulation, in SI units, not for robot control."""

from math import radians

# The visible face of wrist3_link is at z=99 mm. 11 mm palm boss and 1 mm nominal shim.
PALM_XYZ_M = (0.0, 0.0, 0.111)
PALM_RPY_RAD = (0.0, 0.0, 0.0)
HOME_ARM = dict(zip(("j1", "j2", "j3", "j4", "j5", "j6"), map(radians, (0, -105, 100, -85, -90, 0))))
# Implicit PD test settings, not values measured on the FR5.
ARM_PD = dict(zip(HOME_ARM, [(10000, 450), (14000, 560), (9000, 300), (1800, 48), (1400, 35), (600, 12)]))
FINGERS = ("index", "middle", "ring", "pinky", "thumb")
PAIRS = ((1, 2), (4, 5), (7, 8), (10, 11), (14, 15))
HAND_JOINTS = tuple(
    f"right_{digit}_{joint}" for digit in FINGERS[:4] for joint in ("mcp_flex", "pip", "dip")
) + ("right_thumb_cmc_abd", "right_thumb_cmc_flex", "right_thumb_mcp", "right_thumb_ip")
# 6 cable lengths (m) and thumb abduction (rad) in source actuator order.
CLOSE = (0.079, 0.079, 0.079, 0.081, 1.10, 0.032, 0.098)

# Ellipsoid half axes, and center in the distal link. The outward normal is -Y.
# Geometry-only prototypes, no assumption about taxel number or electronics.
PAD_M = ((0.006, 0.0034, 0.009), (0.0, -0.0096, 0.014))
THUMB_PAD_M = ((0.008, 0.004, 0.011), (0.0, -0.0155, 0.015))
