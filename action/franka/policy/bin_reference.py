import torch


class BinPlacementReferencePolicy:
    """Move a grasped object through a slot above and inside a bin."""

    HOLDING_ACTIONS = {"GRASP", "LIFT", "TRANSPORT", "ALIGN", "DESCEND"}
    OPEN_ACTIONS = {"REACH", "RELEASE_STABILIZE", "RETREAT"}

    def __init__(
        self,
        target_offset_xy=(0.0, 0.0),
        pregrasp_height_m=0.010,
        transport_height_m=0.235,
        release_height_m=0.105,
        reach_transit_xy_m=0.035,
    ) -> None:
        self.target_offset_xy = tuple(float(value) for value in target_offset_xy)
        self.pregrasp_height_m = float(pregrasp_height_m)
        self.transport_height_m = float(transport_height_m)
        self.release_height_m = float(release_height_m)
        self.reach_transit_xy_m = float(reach_transit_xy_m)

        if len(self.target_offset_xy) != 2:
            raise ValueError("Bin target offset must contain x and y")
        if min(
            self.pregrasp_height_m,
            self.transport_height_m,
            self.release_height_m,
            self.reach_transit_xy_m,
        ) <= 0.0:
            raise ValueError("Bin placement heights must be positive")
        if self.release_height_m >= self.transport_height_m:
            raise ValueError("Release height must be below transport height")

    @staticmethod
    def _position(state, name):
        if name not in state:
            raise ValueError(f"Bin policy state is missing {name!r}")
        value = torch.as_tensor(state[name], dtype=torch.float32)
        if value.ndim != 2 or value.shape[1] != 3:
            raise ValueError(f"{name} must have shape [batch_size, 3]")
        return value

    def _bin_target(self, support_position, height_m):
        target = support_position.clone()
        target[:, 0] += self.target_offset_xy[0]
        target[:, 1] += self.target_offset_xy[1]
        target[:, 2] += float(height_m)
        return target

    def predict(self, action_name, state, translation_limit_m):
        action_name = str(action_name).upper()
        if action_name not in self.HOLDING_ACTIONS | self.OPEN_ACTIONS:
            raise ValueError(f"Unsupported bin action: {action_name!r}")
        if float(translation_limit_m) <= 0.0:
            raise ValueError("Translation limit must be positive")

        object_position = self._position(state, "object_position")
        support_position = self._position(state, "support_position").to(
            object_position.device
        )
        end_effector = self._position(state, "end_effector").to(
            object_position.device
        )
        target = end_effector.clone()

        if action_name in {"REACH", "GRASP"}:
            left_tip = self._position(state, "left_tip").to(object_position.device)
            right_tip = self._position(state, "right_tip").to(
                object_position.device
            )
            grasp_target = self._position(state, "grasp_target").to(
                object_position.device
            )
            tip_midpoint = (left_tip + right_tip) / 2.0
            desired_tip = grasp_target.clone()
            if action_name == "REACH":
                desired_tip[:, 2] += self.pregrasp_height_m
                xy_error = (
                    desired_tip[:, :2] - tip_midpoint[:, :2]
                ).norm(dim=-1)
                safe_height = (
                    support_position[:, 2] + self.transport_height_m
                )
                desired_tip[:, 2] = torch.where(
                    xy_error > self.reach_transit_xy_m,
                    safe_height,
                    desired_tip[:, 2],
                )
            target += desired_tip - tip_midpoint
        elif action_name == "LIFT":
            target[:, 2] += float(translation_limit_m)
        elif action_name in {"TRANSPORT", "ALIGN"}:
            desired_object = self._bin_target(
                support_position,
                self.transport_height_m,
            )
            if action_name == "TRANSPORT":
                safe_height_reached = (
                    object_position[:, 2]
                    >= desired_object[:, 2] - 0.020
                )
                desired_object[:, :2] = torch.where(
                    safe_height_reached[:, None],
                    desired_object[:, :2],
                    object_position[:, :2],
                )
            target += desired_object - object_position
        elif action_name == "DESCEND":
            desired_object = self._bin_target(
                support_position,
                self.release_height_m,
            )
            target += desired_object - object_position
        elif action_name == "RETREAT":
            target[:, 2] += float(translation_limit_m)

        delta = (target - end_effector).clamp(
            -float(translation_limit_m),
            float(translation_limit_m),
        )
        action = torch.zeros(
            (object_position.shape[0], 5),
            dtype=object_position.dtype,
            device=object_position.device,
        )
        action[:, :3] = delta / float(translation_limit_m)
        action[:, 4] = -1.0 if action_name in self.HOLDING_ACTIONS else 1.0
        return action


__all__ = ["BinPlacementReferencePolicy"]
