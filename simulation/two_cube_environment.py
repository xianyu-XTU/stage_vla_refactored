def create_two_cube_environment(
    device="cuda:0",
    use_vision=False,
    record_video=True,
    seed=61081,
):
    import gymnasium as gym
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg

    from simulation.contact_sensors import install_finger_contact_sensors
    from simulation.franka_gripper_action import FrankaGripperActionCfg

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
    )
    environment_config.scene.robot.actuators[
        "panda_hand"
    ].joint_effort_limit = 40.0

    # Seed-61081 layout used by the old verified two-cube chain.
    environment_config.scene.cube_1.init_state.pos = (
        0.46386252610600415,
        0.08704969531333681,
        0.0203,
    )
    environment_config.scene.cube_2.init_state.pos = (
        0.42334719269070775,
        -0.07558511420069945,
        0.0203,
    )
    environment_config.scene.cube_3.init_state.pos = (
        0.5334817917243997,
        -0.1368953447047614,
        0.0203,
    )

    # Keep object locations fixed while preserving the seeded Franka reset.
    environment_config.events.randomize_cube_positions = None

    # The manual task state machine owns success, failure and time limits.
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
    return environment


def create_ycb_stack_environment(
    object_name,
    device="cuda:0",
    record_video=True,
    seed=61081,
    asset_root=None,
    use_vision=False,
):
    """Replace the movable upper cube with one physics-ready YCB object."""

    import gymnasium as gym
    import isaaclab.sim as simulation_utils
    import isaaclab_tasks
    from isaaclab_tasks.utils import parse_env_cfg

    from simulation.contact_sensors import install_finger_contact_sensors
    from simulation.franka_gripper_action import FrankaGripperActionCfg
    from simulation.ycb_assets import get_physics_ycb_asset
    from simulation.ycb_physics import ensure_generated_physics_asset

    del isaaclab_tasks
    asset = get_physics_ycb_asset(object_name)
    asset.require_physical_profile()
    object_usd = ensure_generated_physics_asset(asset, asset_root)
    object_width, object_depth, object_height = asset.size_xyz_m
    friction_coefficient = 0.8
    force_safety_factor = 4.0
    lift_acceleration_mps2 = 0.5
    initial_force_n = max(
        5.0,
        force_safety_factor
        * float(asset.mass_kg)
        * (9.81 + lift_acceleration_mps2)
        / (2.0 * friction_coefficient),
    )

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
        object_width_m=float(asset.grasp_width_m),
        object_mass_kg=float(asset.mass_kg),
        max_compression_m=float(asset.max_compression_m),
        initial_force_n=initial_force_n,
        couple_finger_targets=True,
    )
    environment_config.scene.robot.actuators[
        "panda_hand"
    ].joint_effort_limit = 40.0

    environment_config.scene.cube_2.spawn = simulation_utils.UsdFileCfg(
        usd_path=str(object_usd),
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
    environment_config.scene.cube_1.init_state.pos = (
        0.46386252610600415,
        0.08704969531333681,
        0.0203,
    )
    environment_config.scene.cube_2.init_state.pos = (
        0.42334719269070775,
        -0.07558511420069945,
        object_height / 2.0 + 0.0003,
    )
    environment_config.scene.cube_2.init_state.rot = (
        asset.upright_rotation_xyzw
    )
    environment_config.scene.cube_3.init_state.pos = (
        0.5334817917243997,
        -0.1368953447047614,
        0.0203,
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
    environment.unwrapped.stage_vla_object_profile = {
        "name": asset.name,
        "label": asset.label,
        "size_xyz_m": (object_width, object_depth, object_height),
        "mass_kg": float(asset.mass_kg),
        "grasp_width_m": float(asset.grasp_width_m),
        "initial_force_n": initial_force_n,
        "friction_coefficient": friction_coefficient,
        "grasp_point": "center_of_mass",
        "usd_path": str(object_usd),
    }
    return environment
