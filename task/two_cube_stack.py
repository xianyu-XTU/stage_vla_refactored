from dataclasses import dataclass

import torch


ACTION_SEQUENCE = (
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
class TwoCubeStackConfig:
    stable_steps: int = 3
    reach_max_steps: int = 600
    grasp_max_steps: int = 160
    lift_max_steps: int = 500
    transport_max_steps: int = 500
    align_max_steps: int = 650
    descend_max_steps: int = 400
    release_stabilize_max_steps: int = 300
    retreat_max_steps: int = 500
    pregrasp_tip_xy_m: float = 0.012
    pregrasp_tip_height_m: float = 0.010
    pregrasp_tip_z_tolerance_m: float = 0.003
    lift_height_m: float = 0.060
    transport_xy_m: float = 0.045
    transport_speed_mps: float = 0.050
    transport_angular_speed_radps: float = 1.0
    align_xy_m: float = 0.010
    align_clearance_m: float = 0.0218
    align_height_tolerance_m: float = 0.015
    descend_height_tolerance_m: float = 0.008
    release_xy_m: float = 0.040
    release_height_tolerance_m: float = 0.010
    retreat_distance_m: float = 0.100
    retreat_height_m: float = 0.080
    object_height_m: float = 0.040
    support_height_m: float = 0.040

    @property
    def stack_center_separation_m(self) -> float:
        return (self.object_height_m + self.support_height_m) / 2.0

    @property
    def align_height_m(self) -> float:
        return self.stack_center_separation_m + self.align_clearance_m

    def max_steps(self, action_name: str) -> int:
        limits = {
            "REACH": self.reach_max_steps,
            "GRASP": self.grasp_max_steps,
            "LIFT": self.lift_max_steps,
            "TRANSPORT": self.transport_max_steps,
            "ALIGN": self.align_max_steps,
            "DESCEND": self.descend_max_steps,
            "RELEASE_STABILIZE": self.release_stabilize_max_steps,
            "RETREAT": self.retreat_max_steps,
        }
        return limits[action_name]


def ycb_stack_config(
    object_size_m,
    *,
    lift_height_m=0.060,
    release_xy_m=0.008,
) -> TwoCubeStackConfig:
    """Build height-aware handoff and success targets for a YCB payload."""

    width, depth, height = (float(value) for value in object_size_m)
    if min(width, depth, height) <= 0.0:
        raise ValueError("Object dimensions must be positive")
    return TwoCubeStackConfig(
        stable_steps=8,
        transport_max_steps=900,
        pregrasp_tip_xy_m=0.015,
        pregrasp_tip_height_m=0.010,
        pregrasp_tip_z_tolerance_m=0.005,
        lift_height_m=float(lift_height_m),
        transport_xy_m=0.025,
        align_xy_m=0.005,
        align_clearance_m=0.015,
        align_height_tolerance_m=0.015,
        descend_height_tolerance_m=0.015,
        release_xy_m=float(release_xy_m),
        release_height_tolerance_m=0.015,
        object_height_m=height,
        support_height_m=0.040,
    )


class TwoCubeStackTask:
    def __init__(
        self,
        action_interface,
        vision_runtime=None,
        config=None,
        action_sequence=None,
        relation=None,
    ) -> None:
        self.action_interface = action_interface
        self.runtime = action_interface.runtime
        self.state_reader = self.runtime.state_reader
        self.vision_runtime = vision_runtime
        self.config = config or TwoCubeStackConfig()
        self.action_sequence = tuple(action_sequence or ACTION_SEQUENCE)
        self.relation = relation

        if not self.action_sequence:
            raise ValueError("Task action sequence cannot be empty")

        unavailable = set(self.action_sequence) - set(
            self.runtime.available_actions
        )
        if unavailable:
            raise ValueError(
                f"Runtime does not provide actions: {sorted(unavailable)}"
            )

        if self.state_reader.num_environments != 1:
            raise ValueError(
                "TwoCubeStackTask currently supports one test environment"
            )

        self.action_index = 0
        self.action_steps = 0
        self.total_steps = 0
        self.stable_count = 0
        self.lost_grasp_count = 0
        self.lift_reference_z = None
        self.completed = False
        self.failed = False
        self.failure_reason = None

    @property
    def current_action(self) -> str | None:
        if self.completed or self.failed:
            return None

        return self.action_sequence[self.action_index]

    @property
    def done(self) -> bool:
        return self.completed or self.failed

    def reset(self, state=None) -> dict:
        if state is None:
            state = self.state_reader.read_state()

        self.runtime.reset(state)
        self.action_index = 0
        self.action_steps = 0
        self.total_steps = 0
        self.stable_count = 0
        self.lost_grasp_count = 0
        self.lift_reference_z = state["object_position"][:, 2].clone()
        self.completed = False
        self.failed = False
        self.failure_reason = None
        self.state_reader.set_skill_progress(0, 0)
        return self.status()

    def status(self) -> dict:
        if self.completed:
            task_status = "success"
        elif self.failed:
            task_status = "failed"
        else:
            task_status = "running"

        return {
            "status": task_status,
            "current_action": self.current_action,
            "action_index": self.action_index,
            "action_steps": self.action_steps,
            "total_steps": self.total_steps,
            "stable_count": self.stable_count,
            "failure_reason": self.failure_reason,
            "planned_actions": self.action_sequence,
            "object": (
                self.state_reader.object_label
                if self.relation is None
                else self.relation.object_label
            ),
            "target": (
                self.state_reader.support_label
                if self.relation is None
                else self.relation.support_label
            ),
        }

    def _action_request(self, action_name, state):
        if self.vision_runtime is None:
            return {
                "action": action_name,
                "object": self.state_reader.object_label,
                "target": self.state_reader.support_label,
                "state": state,
            }, None

        request, vision_result = self.vision_runtime.build_action_request(
            action_name
        )
        request["state"] = state
        return request, vision_result

    def _control_delta_speeds(
        self,
        state_before,
        state_after,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step_dt = float(self.state_reader.base_environment.step_dt)

        linear_speed = (
            state_after["object_position"]
            - state_before["object_position"]
        ).norm(dim=-1) / step_dt

        quaternion_before = state_before["object_quaternion"]
        quaternion_after = state_after["object_quaternion"]
        quaternion_before = quaternion_before / quaternion_before.norm(
            dim=-1,
            keepdim=True,
        )
        quaternion_after = quaternion_after / quaternion_after.norm(
            dim=-1,
            keepdim=True,
        )

        same_hemisphere = torch.where(
            (quaternion_before * quaternion_after).sum(
                dim=-1,
                keepdim=True,
            )
            < 0.0,
            -torch.ones_like(quaternion_before[:, :1]),
            torch.ones_like(quaternion_before[:, :1]),
        )
        quaternion_chord = (
            quaternion_after - same_hemisphere * quaternion_before
        ).norm(dim=-1)
        rotation_angle = 4.0 * torch.asin(
            (0.5 * quaternion_chord).clamp(0.0, 1.0)
        )
        angular_speed = rotation_angle / step_dt
        return linear_speed, angular_speed

    def _ready(
        self,
        action_name,
        state_before,
        state_after,
    ) -> torch.Tensor:
        config = self.config
        object_position = state_after["object_position"]
        support_position = state_after["support_position"]
        relative = object_position - support_position
        xy_distance = relative[:, :2].norm(dim=-1)
        height = relative[:, 2]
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
                    (
                        tip_error[:, 2] - config.pregrasp_tip_height_m
                    ).abs()
                    <= config.pregrasp_tip_z_tolerance_m
                )
                & state_after["gripper_open"]
            )

        if action_name == "GRASP":
            return physical_grasp

        if action_name == "LIFT":
            lift_delta = object_position[:, 2] - self.lift_reference_z
            return physical_grasp & (lift_delta >= config.lift_height_m)

        if action_name == "TRANSPORT":
            return (
                physical_grasp
                & (xy_distance <= config.transport_xy_m)
                & (speed <= config.transport_speed_mps)
                & (angular_speed <= config.transport_angular_speed_radps)
            )

        if action_name == "ALIGN":
            height_error = (height - config.align_height_m).abs()
            return (
                physical_grasp
                & (xy_distance <= config.align_xy_m)
                & (height_error <= config.align_height_tolerance_m)
                & (speed <= config.transport_speed_mps)
            )

        if action_name == "DESCEND":
            height_error = (
                height - config.stack_center_separation_m
            ).abs()
            return (
                physical_grasp
                & (xy_distance <= config.align_xy_m)
                & (height_error <= config.descend_height_tolerance_m)
                & (speed <= config.transport_speed_mps)
            )

        if action_name == "RELEASE_STABILIZE":
            height_error = (
                height - config.stack_center_separation_m
            ).abs()
            return (
                state_after["gripper_open"]
                & (xy_distance <= config.release_xy_m)
                & (height_error <= config.release_height_tolerance_m)
                & (speed <= config.transport_speed_mps)
            )

        end_effector_error = state_after["end_effector"] - object_position
        height_error = (
            height - config.stack_center_separation_m
        ).abs()
        return (
            state_after["gripper_open"]
            & (xy_distance <= config.release_xy_m)
            & (height_error <= config.release_height_tolerance_m)
            & (end_effector_error.norm(dim=-1) >= config.retreat_distance_m)
            & (end_effector_error[:, 2] >= config.retreat_height_m)
            & (speed <= config.transport_speed_mps)
        )

    def _failure(self, action_name, state) -> str | None:
        object_position = state["object_position"]
        support_position = state["support_position"]
        relative = object_position - support_position
        xy_distance = relative[:, :2].norm(dim=-1)

        if action_name in ("LIFT", "TRANSPORT", "ALIGN", "DESCEND"):
            self.lost_grasp_count = (
                self.lost_grasp_count + 1
                if not bool(state["physical_grasp"].all())
                else 0
            )

            if self.lost_grasp_count >= 2:
                return f"{action_name} lost the physical grasp"

        if action_name in ("RELEASE_STABILIZE", "RETREAT"):
            if bool((relative[:, 2] < 0.025).any()):
                return "The upper cube fell below the stack height"

            if bool((xy_distance > 0.15).any()):
                return "The upper cube moved too far from the support cube"

        return None

    @staticmethod
    def _environment_finished(environment_output) -> bool:
        if not isinstance(environment_output, tuple) or len(environment_output) < 4:
            return False

        terminated = torch.as_tensor(environment_output[2])
        truncated = torch.as_tensor(environment_output[3])
        return bool((terminated | truncated).any())

    def step(self) -> dict:
        if self.done:
            raise RuntimeError("Reset the task before stepping it again")

        action_name = self.current_action
        state_before = self.state_reader.read_state()
        request, vision_result = self._action_request(
            action_name,
            state_before,
        )
        action_result = self.action_interface.execute(request)
        state_after = self.state_reader.read_state()

        self.action_steps += 1
        self.total_steps += 1
        ready = bool(
            self._ready(
                action_name,
                state_before,
                state_after,
            ).all()
        )
        self.stable_count = self.stable_count + 1 if ready else 0
        failure_reason = self._failure(action_name, state_after)
        completed_stable_count = self.stable_count
        transitioned = False

        if failure_reason is not None:
            self.failed = True
            self.failure_reason = failure_reason
        elif self.stable_count >= self.config.stable_steps:
            transitioned = True

            if self.action_index == len(self.action_sequence) - 1:
                self.completed = True
            else:
                self.action_index += 1
                self.action_steps = 0
                self.stable_count = 0
                self.lost_grasp_count = 0

                if self.current_action == "LIFT":
                    self.lift_reference_z = (
                        state_after["object_position"][:, 2].clone()
                    )
        elif self.action_steps >= self.config.max_steps(action_name):
            self.failed = True
            self.failure_reason = (
                f"{action_name} timed out after "
                f"{self.config.max_steps(action_name)} steps"
            )
        elif self._environment_finished(action_result["environment_output"]):
            self.failed = True
            self.failure_reason = "The environment ended before task completion"

        self.state_reader.set_skill_progress(
            self.action_steps,
            self.stable_count,
        )

        result = self.status()
        result.update(
            {
                "executed_action": action_name,
                "ready": ready,
                "completed_stable_count": completed_stable_count,
                "transitioned": transitioned,
                "action_result": action_result,
                "state": state_after,
                "vision": vision_result,
            }
        )
        return result

    def run(self, max_total_steps=None) -> dict:
        while not self.done:
            if (
                max_total_steps is not None
                and self.total_steps >= max_total_steps
            ):
                self.failed = True
                self.failure_reason = (
                    f"Task exceeded {max_total_steps} total steps"
                )
                break

            self.step()

        return self.status()
