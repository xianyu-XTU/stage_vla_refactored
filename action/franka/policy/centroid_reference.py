import torch


class CentroidReferencePolicy:
    """Generate the five-dimensional action contract from simulator centroids."""

    HOLDING_ACTIONS = {"GRASP", "LIFT", "TRANSPORT", "ALIGN", "DESCEND"}
    OPEN_ACTIONS = {"REACH", "RELEASE_STABILIZE", "RETREAT"}

    def __init__(
        self,
        object_height_m,
        support_height_m=0.04,
        pregrasp_height_m=0.010,
        align_clearance_m=0.015,
    ) -> None:
        self.object_height_m = float(object_height_m)
        self.support_height_m = float(support_height_m)
        self.pregrasp_height_m = float(pregrasp_height_m)
        self.align_clearance_m = float(align_clearance_m)

        if min(self.object_height_m, self.support_height_m) <= 0.0:
            raise ValueError("Object and support heights must be positive")
        if min(self.pregrasp_height_m, self.align_clearance_m) <= 0.0:
            raise ValueError("Grasp clearances must be positive")

    @property
    def stack_center_separation_m(self) -> float:
        return (self.object_height_m + self.support_height_m) / 2.0

    @staticmethod
    def _position(state, name):
        if name not in state:
            raise ValueError(f"Centroid policy state is missing {name!r}")
        value = torch.as_tensor(state[name], dtype=torch.float32)
        if value.ndim != 2 or value.shape[1] != 3:
            raise ValueError(f"{name} must have shape [batch_size, 3]")
        return value

    def predict(self, action_name, state, translation_limit_m):
        action_name = str(action_name).upper()
        if action_name not in self.HOLDING_ACTIONS | self.OPEN_ACTIONS:
            raise ValueError(f"Unsupported centroid action: {action_name!r}")
        if float(translation_limit_m) <= 0.0:
            raise ValueError("Translation limit must be positive")

        object_position = self._position(state, "object_position")
        support_position = self._position(state, "support_position").to(
            object_position.device
        )
        end_effector = self._position(state, "end_effector").to(
            object_position.device
        )
        batch_size = object_position.shape[0]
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
            target += desired_tip - tip_midpoint
        elif action_name == "LIFT":
            target[:, 2] += float(translation_limit_m)
        elif action_name == "TRANSPORT":
            desired_object = support_position.clone()
            desired_object[:, 2] += (
                self.stack_center_separation_m + self.align_clearance_m
            )
            target += desired_object - object_position
        elif action_name == "ALIGN":
            desired_object = support_position.clone()
            desired_object[:, 2] += (
                self.stack_center_separation_m + self.align_clearance_m
            )
            target += desired_object - object_position
        elif action_name == "DESCEND":
            desired_object = support_position.clone()
            desired_object[:, 2] += self.stack_center_separation_m
            target += desired_object - object_position
        elif action_name == "RETREAT":
            target[:, 2] += float(translation_limit_m)

        delta = (target - end_effector).clamp(
            -float(translation_limit_m),
            float(translation_limit_m),
        )
        action = torch.zeros(
            (batch_size, 5),
            dtype=object_position.dtype,
            device=object_position.device,
        )
        action[:, :3] = delta / float(translation_limit_m)
        action[:, 4] = -1.0 if action_name in self.HOLDING_ACTIONS else 1.0
        return action
