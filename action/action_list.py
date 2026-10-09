from typing import TypedDict


class ActionBinding(TypedDict):
    policy: str
    network: str
    weight: str
    observation_dim: int
    action_dim: int


class RobotBinding(TypedDict):
    controller: str
    observation: str
    actions: dict[str, ActionBinding]


FRANKA_ACTIONS: dict[str, ActionBinding] = {
    "REACH": {
        "policy": "action.franka.policy.reach:ReachPolicy",
        "network": "action.franka.network.reach_network:ReachNetwork",
        "weight": "franka/weight/reach.pt",
        "observation_dim": 52,
        "action_dim": 5,
    },
    "GRASP": {
        "policy": "action.franka.policy.grasp:GraspPolicy",
        "network": "action.franka.network.skill_mlp:SkillMLP",
        "weight": "franka/weight/grasp.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
    "LIFT": {
        "policy": "action.franka.policy.lift:LiftPolicy",
        "network": "action.franka.network.skill_mlp:SkillMLP",
        "weight": "franka/weight/lift.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
    "TRANSPORT": {
        "policy": "action.franka.policy.transport:TransportPolicy",
        "network": "action.franka.network.skill_mlp:SkillMLP",
        "weight": "franka/weight/transport.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
    "ALIGN": {
        "policy": "action.franka.policy.align:AlignPolicy",
        "network": "action.franka.network.skill_mlp:SkillMLP",
        "weight": "franka/weight/align.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
    "DESCEND": {
        "policy": "action.franka.policy.descend:DescendPolicy",
        "network": "action.franka.network.descend_network:DescendNetwork",
        "weight": "franka/weight/descend.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
    "RELEASE_STABILIZE": {
        "policy": (
            "action.franka.policy.release_stabilize:"
            "ReleaseStabilizePolicy"
        ),
        "network": "action.franka.network.gripper_network:GripperNetwork",
        "weight": "franka/weight/release_stabilize.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
    "RETREAT": {
        "policy": "action.franka.policy.retreat:RetreatPolicy",
        "network": "action.franka.network.retreat_network:RetreatNetwork",
        "weight": "franka/weight/retreat.pt",
        "observation_dim": 55,
        "action_dim": 5,
    },
}


ROBOT_LIST: dict[str, RobotBinding] = {
    "franka": {
        "controller": (
            "action.franka.controller.franka_controller:FrankaController"
        ),
        "observation": (
            "action.franka.observation.franka_state_reader:"
            "FrankaStateReader"
        ),
        "actions": FRANKA_ACTIONS,
    },
}


# Actions for the default robot.
ACTION_LIST = FRANKA_ACTIONS


def normalize_robot_name(name: str) -> str:
    return str(name).strip().lower()


def normalize_action_name(name: str) -> str:
    return str(name).strip().upper()


def get_robot_binding(robot_name: str) -> RobotBinding:
    robot_name = normalize_robot_name(robot_name)

    try:
        return ROBOT_LIST[robot_name]
    except KeyError as error:
        raise LookupError(f"Robot {robot_name!r} is not registered") from error


def get_action_binding(
    action_name: str,
    robot_name: str = "franka",
) -> ActionBinding:
    action_name = normalize_action_name(action_name)
    actions = get_robot_binding(robot_name)["actions"]

    try:
        return actions[action_name]
    except KeyError as error:
        raise LookupError(
            f"Action {action_name!r} is not registered for {robot_name!r}"
        ) from error


def register_action(
    name: str,
    *,
    policy: str,
    network: str,
    weight: str,
    observation_dim: int,
    action_dim: int = 5,
    robot_name: str = "franka",
    replace: bool = False,
) -> None:
    action_name = normalize_action_name(name)
    actions = get_robot_binding(robot_name)["actions"]

    if action_name in actions and not replace:
        raise ValueError(f"Action {action_name!r} is already registered")

    actions[action_name] = {
        "policy": policy,
        "network": network,
        "weight": weight,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
    }


def register_robot(
    name: str,
    *,
    controller: str,
    observation: str,
    actions: dict[str, ActionBinding] | None = None,
    replace: bool = False,
) -> None:
    robot_name = normalize_robot_name(name)

    if robot_name in ROBOT_LIST and not replace:
        raise ValueError(f"Robot {robot_name!r} is already registered")

    ROBOT_LIST[robot_name] = {
        "controller": controller,
        "observation": observation,
        "actions": {} if actions is None else actions,
    }
