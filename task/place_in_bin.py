from dataclasses import dataclass

import torch

from task.two_cube_stack import TwoCubeStackTask


BIN_ACTION_SEQUENCE = (
    "REACH",
    "GRASP",
    "LIFT",
    "TRANSPORT",
    "ALIGN",
    "DESCEND",
    "RELEASE_STABILIZE",
    "RETREAT",
)


@dataclass(frozen=True)
class PlaceInBinConfig:
    stable_steps: int = 6
    reach_max_steps: int = 600
    grasp_max_steps: int = 180
    lift_max_steps: int = 500
    transport_max_steps: int = 900
    align_max_steps: int = 300
    descend_max_steps: int = 500
    release_stabilize_max_steps: int = 400
    retreat_max_steps: int = 500
    pregrasp_tip_xy_m: float = 0.015
    pregrasp_tip_height_m: float = 0.010
    pregrasp_tip_z_tolerance_m: float = 0.005
    lift_height_m: float = 0.050
    target_offset_xy: tuple[float, float] = (0.0, 0.0)
    transport_height_m: float = 0.235
    transport_xy_m: float = 0.025
    transport_height_tolerance_m: float = 0.025
    align_xy_m: float = 0.012
    align_height_tolerance_m: float = 0.015
    release_height_m: float = 0.105
    descend_height_tolerance_m: float = 0.015
    bin_inner_half_extents_xy: tuple[float, float] = (0.135, 0.185)
    object_height_m: float = 0.040
    bin_floor_height_m: float = 0.0
    bin_rim_height_m: float = 0.152
    transport_speed_mps: float = 0.060
    transport_angular_speed_radps: float = 1.2
    released_speed_mps: float = 0.080
    retreat_height_m: float = 0.180

    def __post_init__(self):
        if len(self.target_offset_xy) != 2:
            raise ValueError("Bin target offset must contain x and y")
        if len(self.bin_inner_half_extents_xy) != 2:
            raise ValueError("Bin half extents must contain x and y")
        if min(self.bin_inner_half_extents_xy) <= 0.0:
            raise ValueError("Bin half extents must be positive")
        if self.object_height_m <= 0.0:
            raise ValueError("Object height must be positive")
        if not self.bin_floor_height_m < self.bin_rim_height_m:
            raise ValueError("Bin rim must be above its floor")

    def max_steps(self, action_name: str) -> int:
        return {
            "REACH": self.reach_max_steps,
            "GRASP": self.grasp_max_steps,
            "LIFT": self.lift_max_steps,
            "TRANSPORT": self.transport_max_steps,
            "ALIGN": self.align_max_steps,
            "DESCEND": self.descend_max_steps,
            "RELEASE_STABILIZE": self.release_stabilize_max_steps,
            "RETREAT": self.retreat_max_steps,
        }[action_name]


def object_inside_bin(state, config: PlaceInBinConfig) -> torch.Tensor:
    object_position = state["object_position"]
    bin_position = state["support_position"]
    relative = object_position - bin_position
    half_x, half_y = config.bin_inner_half_extents_xy
    maximum_center_height = config.bin_rim_height_m + max(
        0.020,
        config.object_height_m / 2.0,
    )
    return (
        (relative[:, 0].abs() <= half_x)
        & (relative[:, 1].abs() <= half_y)
        & (relative[:, 2] >= config.bin_floor_height_m - 0.015)
        & (relative[:, 2] <= maximum_center_height)
    )


class PlaceInBinTask(TwoCubeStackTask):
    """Place one selected object inside a fixed open bin."""

    def __init__(
        self,
        action_interface,
        config=None,
        action_sequence=None,
    ) -> None:
        super().__init__(
            action_interface,
            config=config or PlaceInBinConfig(),
            action_sequence=action_sequence or BIN_ACTION_SEQUENCE,
        )

    def _target_relative(self, state):
        relative = state["object_position"] - state["support_position"]
        target_xy = torch.as_tensor(
            self.config.target_offset_xy,
            dtype=relative.dtype,
            device=relative.device,
        )
        return relative, relative[:, :2] - target_xy

    def _ready(self, action_name, state_before, state_after):
        config = self.config
        relative, target_xy_error = self._target_relative(state_after)
        target_xy_distance = target_xy_error.norm(dim=-1)
        speed, angular_speed = self._control_delta_speeds(
            state_before,
            state_after,
        )
        physical_grasp = state_after["physical_grasp"]

        if action_name == "REACH":
            tip_midpoint = (
                state_after["left_tip"] + state_after["right_tip"]
            ) / 2.0
            tip_error = tip_midpoint - state_after["grasp_target"]
            return (
                (tip_error[:, :2].norm(dim=-1) <= config.pregrasp_tip_xy_m)
                & (
                    (tip_error[:, 2] - config.pregrasp_tip_height_m).abs()
                    <= config.pregrasp_tip_z_tolerance_m
                )
                & state_after["gripper_open"]
            )

        if action_name == "GRASP":
            return physical_grasp

        if action_name == "LIFT":
            lift_delta = (
                state_after["object_position"][:, 2] - self.lift_reference_z
            )
            return physical_grasp & (lift_delta >= config.lift_height_m)

        if action_name == "TRANSPORT":
            height_error = (relative[:, 2] - config.transport_height_m).abs()
            return (
                physical_grasp
                & (target_xy_distance <= config.transport_xy_m)
                & (height_error <= config.transport_height_tolerance_m)
                & (speed <= config.transport_speed_mps)
                & (angular_speed <= config.transport_angular_speed_radps)
            )

        if action_name == "ALIGN":
            height_error = (relative[:, 2] - config.transport_height_m).abs()
            return (
                physical_grasp
                & (target_xy_distance <= config.align_xy_m)
                & (height_error <= config.align_height_tolerance_m)
                & (speed <= config.transport_speed_mps)
            )

        if action_name == "DESCEND":
            height_error = (relative[:, 2] - config.release_height_m).abs()
            return (
                physical_grasp
                & (target_xy_distance <= config.align_xy_m)
                & (height_error <= config.descend_height_tolerance_m)
                & (speed <= config.transport_speed_mps)
            )

        inside = object_inside_bin(state_after, config)
        if action_name == "RELEASE_STABILIZE":
            return (
                state_after["gripper_open"]
                & inside
                & (state_after["object_speed"] <= config.released_speed_mps)
            )

        end_effector_height = (
            state_after["end_effector"][:, 2]
            - state_after["support_position"][:, 2]
        )
        return (
            state_after["gripper_open"]
            & inside
            & (end_effector_height >= config.bin_rim_height_m + config.retreat_height_m)
            & (state_after["object_speed"] <= config.released_speed_mps)
        )

    def _failure(self, action_name, state):
        if action_name in {"LIFT", "TRANSPORT", "ALIGN", "DESCEND"}:
            self.lost_grasp_count = (
                self.lost_grasp_count + 1
                if not bool(state["physical_grasp"].all())
                else 0
            )
            if self.lost_grasp_count >= 2:
                return f"{action_name} lost the physical grasp"

        relative = state["object_position"] - state["support_position"]
        if action_name in {"RELEASE_STABILIZE", "RETREAT"}:
            outer_x = self.config.bin_inner_half_extents_xy[0] + 0.08
            outer_y = self.config.bin_inner_half_extents_xy[1] + 0.08
            if bool((relative[:, 2] < self.config.bin_floor_height_m - 0.04).any()):
                return "The object fell below the basket floor"
            if bool(
                ((relative[:, 0].abs() > outer_x)
                | (relative[:, 1].abs() > outer_y)).any()
            ):
                return "The object landed outside the basket"
        return None


__all__ = [
    "BIN_ACTION_SEQUENCE",
    "PlaceInBinConfig",
    "PlaceInBinTask",
    "object_inside_bin",
]
