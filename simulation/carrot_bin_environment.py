from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SORTING_BIN_USD = (
    PROJECT_ROOT
    / "assets"
    / "IsaacLab"
    / "Mimic"
    / "nut_pour_task"
    / "nut_pour_assets"
    / "sorting_bin_blue.usd"
)

CARROT_ASSET_NAMES = ("cube_1", "cube_2", "cube_3")
CARROT_LABELS = ("carrot_1", "carrot_2", "carrot_3")
CARROT_START_POSITIONS = (
    (0.32, -0.20, 0.0263),
    (0.50, -0.24, 0.0263),
    (0.68, -0.20, 0.0263),
)
CARROT_BIN_SLOTS_XY = (
    (0.0, -0.105),
    (0.0, 0.0),
    (0.0, 0.105),
)
BIN_POSITION = (0.46, 0.17, 0.0203)
BIN_SCALE = (1.8, 1.8, 3.0)
BIN_INNER_HALF_EXTENTS_XY = (0.135, 0.185)
BIN_RIM_HEIGHT_M = 0.152


def create_three_carrot_bin_environment(
    device="cuda:0",
    record_video=True,
    seed=61081,
    asset_root=None,
):
    """Create one Franka scene with three carrots and a fixed sorting bin."""

    import gymnasium as gym
    import isaaclab.sim as simulation_utils
    import isaaclab_tasks
    from isaaclab.assets import RigidObjectCfg
    from isaaclab_tasks.utils import parse_env_cfg

    from simulation.contact_sensors import install_finger_contact_sensors
    from simulation.franka_gripper_action import FrankaGripperActionCfg
    from simulation.ycb_assets import get_physics_ycb_asset
    from simulation.ycb_physics import ensure_generated_physics_asset

    del isaaclab_tasks
    if not SORTING_BIN_USD.is_file():
        raise FileNotFoundError(f"Sorting-bin USD is missing: {SORTING_BIN_USD}")

    carrot = get_physics_ycb_asset("carrot")
    carrot.require_physical_profile()
    carrot_usd = ensure_generated_physics_asset(carrot, asset_root)
    friction_coefficient = 0.8

    environment_config = parse_env_cfg(
        "IsaacContrib-Stack-Cube-Franka-IK-Rel",
        device=device,
        num_envs=1,
    )
    environment_config.seed = int(seed)
    environment_config.actions.arm_action.scale = 1.0
    environment_config.actions.gripper_action = FrankaGripperActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        object_width_m=float(carrot.grasp_width_m),
        object_mass_kg=float(carrot.mass_kg),
        max_compression_m=float(carrot.max_compression_m),
        initial_force_n=5.0,
        couple_finger_targets=True,
    )
    environment_config.scene.robot.actuators[
        "panda_hand"
    ].joint_effort_limit = 40.0

    environment_config.scene.blue_sorting_bin = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BlueSortingBin",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=BIN_POSITION,
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        spawn=simulation_utils.UsdFileCfg(
            usd_path=str(SORTING_BIN_USD),
            scale=BIN_SCALE,
            rigid_props=simulation_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
            ),
            semantic_tags=[("class", "basket")],
        ),
    )

    for asset_name, position in zip(
        CARROT_ASSET_NAMES,
        CARROT_START_POSITIONS,
    ):
        asset_config = getattr(environment_config.scene, asset_name)
        asset_config.spawn = simulation_utils.UsdFileCfg(
            usd_path=str(carrot_usd),
            scale=(1.0, 1.0, 1.0),
            physics_material=simulation_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="max",
                static_friction=friction_coefficient,
                dynamic_friction=friction_coefficient,
                restitution=0.0,
            ),
            semantic_tags=[("class", "carrot")],
        )
        asset_config.init_state.pos = position
        asset_config.init_state.rot = carrot.upright_rotation_xyzw

    environment_config.events.randomize_cube_positions = None
    environment_config.episode_length_s = 1.0e6
    environment_config.is_finite_horizon = True
    environment_config.terminations.time_out = None
    environment_config.terminations.success = None
    environment_config.terminations.cube_1_dropping = None
    environment_config.terminations.cube_2_dropping = None
    environment_config.terminations.cube_3_dropping = None

    install_finger_contact_sensors(environment_config)
    if record_video:
        from video import install_observer_camera

        install_observer_camera(environment_config)

    print("[INFO]: Creating three-carrot basket environment...", flush=True)
    environment = gym.make(
        "IsaacContrib-Stack-Cube-Franka-IK-Rel",
        cfg=environment_config,
    )
    print("[INFO]: Three-carrot basket environment created.", flush=True)
    environment.unwrapped.stage_vla_bin_profile = {
        "asset_names": CARROT_ASSET_NAMES,
        "labels": CARROT_LABELS,
        "slots_xy": CARROT_BIN_SLOTS_XY,
        "bin_position": BIN_POSITION,
        "bin_scale": BIN_SCALE,
        "bin_inner_half_extents_xy": BIN_INNER_HALF_EXTENTS_XY,
        "bin_rim_height_m": BIN_RIM_HEIGHT_M,
        "carrot_usd": str(carrot_usd),
        "bin_usd": str(SORTING_BIN_USD),
    }
    return environment


__all__ = [
    "BIN_INNER_HALF_EXTENTS_XY",
    "BIN_POSITION",
    "BIN_RIM_HEIGHT_M",
    "BIN_SCALE",
    "CARROT_ASSET_NAMES",
    "CARROT_BIN_SLOTS_XY",
    "CARROT_LABELS",
    "CARROT_START_POSITIONS",
    "SORTING_BIN_USD",
    "create_three_carrot_bin_environment",
]
