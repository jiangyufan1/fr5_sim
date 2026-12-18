"""Single fixed-base FR5 and Aero Hand Open articulation. Import after AppLauncher."""

from pathlib import Path
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg, ArticulationRootPropertiesCfg
from settings import HOME_ARM, HAND_JOINTS

USD_FILE = Path(__file__).resolve().with_name("fr5_aero.usd")

# Tendon and spring torques must be applied by the runner at every physics step.
FR5_AERO_CFG = ArticulationCfg(
    prim_path="/World/FR5_Aero",
    spawn=UsdFileCfg(
        usd_path=str(USD_FILE),
        articulation_props=ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={**HOME_ARM, **dict.fromkeys(HAND_JOINTS, 0.0)}, joint_vel={".*": 0.0}
    ),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=["j[1-6]"], stiffness=None, damping=None),
        "hand": ImplicitActuatorCfg(joint_names_expr=["right_.*"], stiffness=None, damping=None),
    },
)
