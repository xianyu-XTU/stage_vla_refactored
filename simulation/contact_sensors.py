LEFT_SENSOR_NAME = "left_finger_contact"
RIGHT_SENSOR_NAME = "right_finger_contact"


def install_finger_contact_sensors(environment_config) -> None:
    from isaaclab_physx.sensors import ContactSensorCfg

    robot_spawn = environment_config.scene.robot.spawn
    robot_spawn.activate_contact_sensors = True

    environment_config.scene.left_finger_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        update_period=0.0,
        history_length=4,
        debug_vis=False,
    )
    environment_config.scene.right_finger_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        update_period=0.0,
        history_length=4,
        debug_vis=False,
    )
