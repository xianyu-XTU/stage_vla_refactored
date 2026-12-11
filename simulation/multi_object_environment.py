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

OBJECT_ASSET_NAMES = ("cube_1", "cube_2", "cube_3")
OBJECT_START_XY = ((0.28, -0.27), (0.48, -0.30), (0.68, -0.27))
BIN_POSITIONS = {
    "left": (0.28, 0.18, 0.0203),
    "right": (0.60, 0.18, 0.0203),
}
BIN_ASSET_NAMES = {"left": "left_sorting_bin", "right": "right_sorting_bin"}
BIN_SCALE = (1.8, 1.8, 3.0)
BIN_INNER_HALF_EXTENTS_XY = (0.135, 0.185)
BIN_RIM_HEIGHT_M = 0.152


def _initial_force(asset, friction_coefficient=0.8):
    force_safety_factor = 4.0
    lift_acceleration_mps2 = 0.5
    required_force = max(
        5.0,
        force_safety_factor
        * float(asset.mass_kg)
        * (9.81 + lift_acceleration_mps2)
        / (2.0 * friction_coefficient),
    )
    if float(asset.size_xyz_m[2]) >= 0.150:
        required_force = max(required_force, 20.0)
    return required_force


def placement_release_height(asset) -> float:
    """Choose a release center height that keeps the Franka palm above the rim."""

    if asset.placement_release_height_m is not None:
        return float(asset.placement_release_height_m)
    object_height_m = float(asset.size_xyz_m[2])
    return min(0.165, max(0.140, object_height_m / 2.0 + 0.070))


def transport_handoff_lift_height(asset) -> float:
    """Require enough lift to clear the table before transport takes over."""

    object_height_m = float(asset.size_xyz_m[2])
    if object_height_m >= 0.150:
        return 0.010
    return min(float(asset.lift_height_m), 0.050)


def configure_gripper_for_asset(environment, asset) -> float:
    """Switch the force-feedback gripper to one selected object profile."""

    base_environment = getattr(environment, "unwrapped", environment)
    gripper_action = base_environment.action_manager.get_term("gripper_action")
    initial_force_n = _initial_force(asset)
    gripper_action.configure_object(
        object_width_m=asset.grasp_width_m,
        max_compression_m=asset.max_compression_m,
        initial_force_n=initial_force_n,
    )
    return initial_force_n


def create_multi_object_sorting_environment(
    object_names,
    device="cuda:0",
    record_video=True,
    seed=61081,
    asset_root=None,
    use_vision=False,
):
    """Create three heterogeneous objects and two fixed sorting baskets."""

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
    object_names = tuple(object_names)
    if len(object_names) != len(OBJECT_ASSET_NAMES):
        raise ValueError("The multi-object scene requires exactly three objects")
    if not SORTING_BIN_USD.is_file():
        raise FileNotFoundError(f"Sorting-bin USD is missing: {SORTING_BIN_USD}")

    assets = tuple(get_physics_ycb_asset(name) for name in object_names)
    for asset in assets:
        asset.require_physical_profile()
    object_usds = tuple(
        ensure_generated_physics_asset(asset, asset_root) for asset in assets
    )
    friction_coefficient = 0.8

    environment_config = parse_env_cfg(
        "IsaacContrib-Stack-Cube-Franka-IK-Rel",
        device=device,
        num_envs=1,
    )
    environment_config.seed = int(seed)
    environment_config.actions.arm_action.scale = 1.0
    first_asset = assets[0]
    environment_config.actions.gripper_action = FrankaGripperActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        object_width_m=float(first_asset.grasp_width_m),
        object_mass_kg=float(first_asset.mass_kg),
        max_compression_m=float(first_asset.max_compression_m),
        initial_force_n=_initial_force(first_asset),
        couple_finger_targets=True,
    )
    environment_config.scene.robot.actuators[
        "panda_hand"
    ].joint_effort_limit = 40.0

    for scene_name, asset, usd_path, start_xy in zip(
        OBJECT_ASSET_NAMES,
        assets,
        object_usds,
        OBJECT_START_XY,
    ):
        scene_object = getattr(environment_config.scene, scene_name)
        scene_object.spawn = simulation_utils.UsdFileCfg(
            usd_path=str(usd_path),
            scale=(1.0, 1.0, 1.0),
            physics_material=simulation_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="max",
                static_friction=friction_coefficient,
                dynamic_friction=friction_coefficient,
                restitution=0.0,
            ),
            semantic_tags=[("class", asset.label)],
        )
        scene_object.init_state.pos = (
            start_xy[0],
            start_xy[1],
            float(asset.size_xyz_m[2]) / 2.0 + 0.0003,
        )
        scene_object.init_state.rot = asset.upright_rotation_xyzw

    for bin_label, position in BIN_POSITIONS.items():
        setattr(
            environment_config.scene,
            BIN_ASSET_NAMES[bin_label],
            RigidObjectCfg(
                prim_path=(
                    "{ENV_REGEX_NS}/"
                    + ("LeftSortingBin" if bin_label == "left" else "RightSortingBin")
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=position,
                    rot=(0.0, 0.0, 0.0, 1.0),
                ),
                spawn=simulation_utils.UsdFileCfg(
                    usd_path=str(SORTING_BIN_USD),
                    scale=BIN_SCALE,
                    rigid_props=simulation_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=True,
                    ),
                    semantic_tags=[("class", f"{bin_label}_basket")],
                ),
            ),
        )

    environment_config.events.randomize_cube_positions = None
    environment_config.episode_length_s = 1.0e6
    environment_config.is_finite_horizon = True
    environment_config.terminations.time_out = None
    environment_config.terminations.success = None
    environment_config.terminations.cube_1_dropping = None
    environment_config.terminations.cube_2_dropping = None
    environment_config.terminations.cube_3_dropping = None

    install_finger_contact_sensors(environment_config)
    if use_vision:
        from vision import install_rgbd_camera

        install_rgbd_camera(environment_config)
    if record_video:
        from video import install_observer_camera

        install_observer_camera(environment_config)

    environment = gym.make(
        "IsaacContrib-Stack-Cube-Franka-IK-Rel",
        cfg=environment_config,
    )
    environment.unwrapped.stage_vla_multi_object_profile = {
        "scene_asset_names": OBJECT_ASSET_NAMES,
        "object_names": object_names,
        "bin_asset_names": BIN_ASSET_NAMES,
        "bin_positions": BIN_POSITIONS,
        "bin_inner_half_extents_xy": BIN_INNER_HALF_EXTENTS_XY,
        "bin_rim_height_m": BIN_RIM_HEIGHT_M,
    }
    return environment


__all__ = [
    "BIN_ASSET_NAMES",
    "BIN_INNER_HALF_EXTENTS_XY",
    "BIN_POSITIONS",
    "BIN_RIM_HEIGHT_M",
    "OBJECT_ASSET_NAMES",
    "configure_gripper_for_asset",
    "create_multi_object_sorting_environment",
    "placement_release_height",
    "transport_handoff_lift_height",
]
