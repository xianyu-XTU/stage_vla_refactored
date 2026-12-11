import os

import torch
from torch import Tensor

from action.franka.controller.upright import object_upright_axis_angle_xyzw

class FrankaController:
    ACTION_DIM = 5
    ISAAC_ACTION_DIM = 7
    YAW_LIMIT_RAD = 0.02
    HOLDING_ACTIONS = {"GRASP", "LIFT", "TRANSPORT", "ALIGN", "DESCEND"}
    OPEN_ACTIONS = {"REACH", "RELEASE_STABILIZE", "RETREAT"}

    TRANSLATION_LIMITS_M = {
        "REACH": 0.005,
        "GRASP": 0.005,
        "LIFT": 0.005,
        "TRANSPORT": 0.005,
        "ALIGN": 0.005,
        "DESCEND": 0.003,
        "RELEASE_STABILIZE": 0.003,
        "RETREAT": 0.005,
    }

    def __init__(
        self,
        environment=None,
        device=None,
        translation_limits_m=None,
        object_local_up_axis=None,
        carry_leveling_max_angle_rad=0.0,
    ) -> None:
        self.environment = environment

        if device is None and environment is not None:
            base_environment = getattr(environment, "unwrapped", environment)
            device = getattr(base_environment, "device", None)

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.object_local_up_axis = object_local_up_axis
        self.carry_leveling_max_angle_rad = float(
            carry_leveling_max_angle_rad
        )
        if self.object_local_up_axis not in {None, "y", "-y", "z"}:
            raise ValueError("Object local up axis must be 'y', '-y', or 'z'")
        if not 0.0 <= self.carry_leveling_max_angle_rad <= float(
            torch.pi / 2.0
        ):
            raise ValueError("Carry leveling angle must lie in [0, pi/2]")
        self.translation_limits_m = dict(self.TRANSLATION_LIMITS_M)
        self.yaw_limit_rad = float(os.environ.get('STAGE_YAW_LIMIT', self.YAW_LIMIT_RAD))

        for action_name, limit_m in (translation_limits_m or {}).items():
            action_name = str(action_name).upper()
            if action_name not in self.translation_limits_m:
                raise ValueError(
                    f"Unsupported Franka translation limit: {action_name!r}"
                )
            if float(limit_m) <= 0.0:
                raise ValueError("Translation limits must be positive")
            self.translation_limits_m[action_name] = float(limit_m)

    def to_isaac_action(
        self,
        action_name: str,
        action: Tensor,
        state=None,
    ) -> Tensor:
        action_name = str(action_name).upper()

        action = torch.as_tensor(
            action,
            dtype=torch.float32,
            device=self.device,
        )

        action = torch.clamp(action, min=-1.0, max=1.0)
        action = action.clone()

        if action_name in self.HOLDING_ACTIONS:
            action[:, 4] = -action[:, 4].abs()
        elif action_name in self.OPEN_ACTIONS:
            action[:, 4] = action[:, 4].abs()
        else:
            raise ValueError(f"Unsupported Franka action: {action_name!r}")

        isaac_action = torch.zeros(
            (action.shape[0], self.ISAAC_ACTION_DIM),
            dtype=action.dtype,
            device=self.device,
        )

        translation_limit = self.translation_limits_m[action_name]

        isaac_action[:, :3] = action[:, :3] * translation_limit
        isaac_action[:, 5] = action[:, 3] * self.yaw_limit_rad
        isaac_action[:, 6] = action[:, 4]

        if (
            state is not None
            and action_name in self.HOLDING_ACTIONS
            and self.object_local_up_axis is not None
            and self.carry_leveling_max_angle_rad > 0.0
        ):
            correction = object_upright_axis_angle_xyzw(
                state["object_quaternion"],
                local_up_axis=self.object_local_up_axis,
                max_angle_rad=self.carry_leveling_max_angle_rad,
            ).to(device=self.device, dtype=action.dtype)
            physical_grasp = torch.as_tensor(
                state["physical_grasp"],
                dtype=torch.bool,
                device=self.device,
            )
            isaac_action[physical_grasp, 3:5] = correction[physical_grasp]

        return isaac_action

    def step(self, action_name: str, action: Tensor):
        if self.environment is None:
            raise RuntimeError("FrankaController requires an IsaacLab environment")

        isaac_action = self.to_isaac_action(action_name, action)
        return self.environment.step(isaac_action)
