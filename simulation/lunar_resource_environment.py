"""IsaacLab scene matching the lunar resource recovery competition field."""

from __future__ import annotations

from task.lunar_resource_challenge import (
    RECOVERY_ZONE_CENTER_XY_M,
    RECOVERY_ZONE_SIZE_M,
    RESOURCE_COLORS,
    RESOURCE_LABELS,
    RESOURCE_SCENE_NAMES,
    RESOURCE_SIZE_XYZ_M,
    SIM_FIELD_CENTER_XY_M,
    SIM_FIELD_SIZE_XY_M,
    generate_resource_positions,
    get_lunar_round,
)


RECOVERY_ZONE_ASSET_NAME = "recovery_zone"
RESOURCE_CENTER_HEIGHT_M = RESOURCE_SIZE_XYZ_M[2] / 2.0 + 0.0003


def create_lunar_resource_environment(
    round_name="challenge",
    device="cuda:0",
    record_video=True,
    seed=61081,
):
    """Create five colored resources, a lunar field and a red recovery zone."""

    import gymnasium as gym
    import isaaclab.sim as simulation_utils
    import isaaclab_tasks
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab_tasks.utils import parse_env_cfg

    from simulation.contact_sensors import install_finger_contact_sensors
    from simulation.franka_gripper_action import FrankaGripperActionCfg

    del isaaclab_tasks
    round_spec = get_lunar_round(round_name)
    positions_xy = generate_resource_positions(round_spec.name, seed)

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
        object_width_m=RESOURCE_SIZE_XYZ_M[1],
        object_mass_kg=0.05,
        max_compression_m=0.012,
        initial_force_n=5.0,
        couple_finger_targets=True,
    )
    environment_config.scene.robot.actuators[
        "panda_hand"
    ].joint_effort_limit = 40.0

    cube_properties = simulation_utils.RigidBodyPropertiesCfg(
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=1,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        max_depenetration_velocity=5.0,
        disable_gravity=False,
    )
    material = simulation_utils.RigidBodyMaterialCfg(
        friction_combine_mode="max",
        restitution_combine_mode="max",
        static_friction=0.8,
        dynamic_friction=0.8,
        restitution=0.0,
    )
    color_values = {
        "blue": (0.02, 0.25, 0.90),
        "yellow": (1.00, 0.62, 0.02),
    }
    for scene_name, label, color, position_xy in zip(
        RESOURCE_SCENE_NAMES,
        RESOURCE_LABELS,
        RESOURCE_COLORS,
        positions_xy,
    ):
        setattr(
            environment_config.scene,
            scene_name,
            RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/LunarResource_{scene_name[-1]}",
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(position_xy[0], position_xy[1], RESOURCE_CENTER_HEIGHT_M),
                    rot=(0.0, 0.0, 0.0, 1.0),
                ),
                spawn=simulation_utils.CuboidCfg(
                    size=RESOURCE_SIZE_XYZ_M,
                    rigid_props=cube_properties,
                    mass_props=simulation_utils.MassPropertiesCfg(mass=0.05),
                    collision_props=simulation_utils.CollisionPropertiesCfg(),
                    physics_material=material,
                    visual_material=simulation_utils.PreviewSurfaceCfg(
                        diffuse_color=color_values[color],
                        roughness=0.55,
                    ),
                    semantic_tags=[("class", label)],
                ),
            ),
        )

    field_size_x, field_size_y = SIM_FIELD_SIZE_XY_M
    environment_config.scene.lunar_field = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LunarField",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(SIM_FIELD_CENTER_XY_M[0], SIM_FIELD_CENTER_XY_M[1], -0.0021),
        ),
        spawn=simulation_utils.CuboidCfg(
            size=(field_size_x, field_size_y, 0.004),
            collision_props=simulation_utils.CollisionPropertiesCfg(
                collision_enabled=False,
            ),
            visual_material=simulation_utils.PreviewSurfaceCfg(
                diffuse_color=(0.26, 0.27, 0.29),
                roughness=0.92,
            ),
        ),
    )

    # A translucent, non-colliding rigid marker supplies a stable target frame.
    environment_config.scene.recovery_zone = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/RecoveryZone",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(
                RECOVERY_ZONE_CENTER_XY_M[0],
                RECOVERY_ZONE_CENTER_XY_M[1],
                -0.0010,
            ),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        spawn=simulation_utils.CuboidCfg(
            size=(RECOVERY_ZONE_SIZE_M[0], RECOVERY_ZONE_SIZE_M[1], 0.002),
            rigid_props=simulation_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
            ),
            mass_props=simulation_utils.MassPropertiesCfg(mass=1.0),
            collision_props=simulation_utils.CollisionPropertiesCfg(
                collision_enabled=False,
            ),
            visual_material=simulation_utils.PreviewSurfaceCfg(
                diffuse_color=(0.75, 0.02, 0.02),
                opacity=0.18,
                roughness=0.8,
            ),
        ),
    )

    border_thickness = 0.008
    border_height = 0.006
    border_specs = {
        "near": (
            (RECOVERY_ZONE_SIZE_M[0], border_thickness, border_height),
            (
                RECOVERY_ZONE_CENTER_XY_M[0],
                RECOVERY_ZONE_CENTER_XY_M[1] - RECOVERY_ZONE_SIZE_M[1] / 2.0,
                border_height / 2.0,
            ),
        ),
        "far": (
            (RECOVERY_ZONE_SIZE_M[0], border_thickness, border_height),
            (
                RECOVERY_ZONE_CENTER_XY_M[0],
                RECOVERY_ZONE_CENTER_XY_M[1] + RECOVERY_ZONE_SIZE_M[1] / 2.0,
                border_height / 2.0,
            ),
        ),
        "left": (
            (border_thickness, RECOVERY_ZONE_SIZE_M[1], border_height),
            (
                RECOVERY_ZONE_CENTER_XY_M[0] - RECOVERY_ZONE_SIZE_M[0] / 2.0,
                RECOVERY_ZONE_CENTER_XY_M[1],
                border_height / 2.0,
            ),
        ),
        "right": (
            (border_thickness, RECOVERY_ZONE_SIZE_M[1], border_height),
            (
                RECOVERY_ZONE_CENTER_XY_M[0] + RECOVERY_ZONE_SIZE_M[0] / 2.0,
                RECOVERY_ZONE_CENTER_XY_M[1],
                border_height / 2.0,
            ),
        ),
    }
    for name, (size, position) in border_specs.items():
        setattr(
            environment_config.scene,
            f"recovery_border_{name}",
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/RecoveryBorder_{name.title()}",
                init_state=AssetBaseCfg.InitialStateCfg(pos=position),
                spawn=simulation_utils.CuboidCfg(
                    size=size,
                    collision_props=simulation_utils.CollisionPropertiesCfg(
                        collision_enabled=False,
                    ),
                    visual_material=simulation_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.95, 0.01, 0.01),
                        emissive_color=(0.12, 0.0, 0.0),
                        roughness=0.65,
                    ),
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
    if record_video:
        from video import install_observer_camera

        install_observer_camera(environment_config)

    print("[INFO]: Creating lunar resource competition environment...", flush=True)
    environment = gym.make(
        "IsaacContrib-Stack-Cube-Franka-IK-Rel",
        cfg=environment_config,
    )
    print("[INFO]: Lunar resource environment created.", flush=True)
    environment.unwrapped.stage_vla_lunar_profile = {
        "round": round_spec.name,
        "instruction": round_spec.instruction,
        "perception_mode": "simulator_ground_truth",
        "field_size_m": (1.0, 0.6),
        "resource_scene_names": RESOURCE_SCENE_NAMES,
        "resource_labels": RESOURCE_LABELS,
        "resource_colors": RESOURCE_COLORS,
        "resource_positions_xy_m": positions_xy,
        "recovery_zone_asset_name": RECOVERY_ZONE_ASSET_NAME,
        "recovery_zone_center_xy_m": RECOVERY_ZONE_CENTER_XY_M,
        "recovery_zone_size_m": RECOVERY_ZONE_SIZE_M,
    }
    return environment


__all__ = [
    "RECOVERY_ZONE_ASSET_NAME",
    "RESOURCE_CENTER_HEIGHT_M",
    "create_lunar_resource_environment",
]
