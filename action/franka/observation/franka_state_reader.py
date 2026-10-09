import torch
from torch import Tensor

from action.franka.observation.grasp_target import oriented_grasp_target


class FrankaStateReader:
    REACH_OBSERVATION_DIM = 52
    SKILL_OBSERVATION_DIM = 55
    ACTION_DIM = 5

    def __init__(
        self,
        environment,
        object_asset_name="cube_2",
        support_asset_name="cube_1",
        object_label=None,
        support_label=None,
        object_size_m=(0.04, 0.04, 0.04),
        policy_object_size_m=None,
        stable_steps=3,
        episode_steps=80,
        max_force_n=40.0,
        grasp_height_ratio=0.5,
        object_local_up_axis="z",
        use_object_center_of_mass=False,
        device=None,
    ) -> None:
        self.environment = environment
        self.base_environment = getattr(environment, "unwrapped", environment)

        if device is None:
            device = getattr(self.base_environment, "device", None)

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.object_asset_name = object_asset_name
        self.support_asset_name = support_asset_name
        self.object_label = object_asset_name if object_label is None else object_label
        self.support_label = (
            support_asset_name if support_label is None else support_label
        )
        self.stable_steps = stable_steps
        self.episode_steps = episode_steps
        self.max_force_n = max_force_n
        self.grasp_height_ratio = grasp_height_ratio
        self.object_local_up_axis = object_local_up_axis
        self.use_object_center_of_mass = bool(use_object_center_of_mass)

        self.scene = self.base_environment.scene
        self.robot = self.scene["robot"]
        self.arm_joint_ids, _ = self.robot.find_joints(
            ["panda_joint[1-7]"],
            preserve_order=True,
        )
        self.gripper_joint_ids, _ = self.robot.find_joints(
            self.base_environment.cfg.gripper_joint_names,
        )

        joint_position = self._to_tensor(self.robot.data.joint_pos)
        self.num_environments = joint_position.shape[0]
        self.object_size_m = self._batch_vector(object_size_m, 3)
        self.policy_object_size_m = self._batch_vector(
            object_size_m
            if policy_object_size_m is None
            else policy_object_size_m,
            3,
        )

        self.previous_action = torch.zeros(
            (self.num_environments, self.ACTION_DIM),
            dtype=torch.float32,
            device=self.device,
        )
        self.previous_force = torch.zeros(
            (self.num_environments, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self.step_count = torch.zeros(
            self.num_environments,
            dtype=torch.float32,
            device=self.device,
        )
        self.stable_count = torch.zeros_like(self.step_count)
        self.target_force_n = torch.zeros_like(self.step_count)

    def _to_tensor(self, value, dtype=torch.float32) -> Tensor:
        if hasattr(value, "torch"):
            value = value.torch

        return torch.as_tensor(
            value,
            dtype=dtype,
            device=self.device,
        )

    def _batch_vector(self, value, width) -> Tensor:
        value = self._to_tensor(value)

        if value.ndim == 1:
            value = value.unsqueeze(0).expand(self.num_environments, width)

        return value.clone()

    def _frame_positions(self):
        frame = self.scene["ee_frame"]
        frame_names = list(frame.data.target_frame_names)
        positions = self._to_tensor(frame.data.target_pos_w)

        end_effector_index = frame_names.index("end_effector")
        left_tip_index = frame_names.index("tool_leftfinger")
        right_tip_index = frame_names.index("tool_rightfinger")

        return (
            positions[:, end_effector_index, :3],
            positions[:, left_tip_index, :3],
            positions[:, right_tip_index, :3],
        )

    def _contact_force(self, sensor_name) -> Tensor:
        force_vectors = self.scene[sensor_name].data.net_forces_w
        force_vectors = self._to_tensor(force_vectors)
        force_magnitude = torch.linalg.vector_norm(force_vectors, dim=-1)

        if force_magnitude.ndim == 1:
            return force_magnitude

        return force_magnitude.reshape(self.num_environments, -1).amax(dim=-1)

    def _read_target_force(self) -> Tensor:
        action_manager = getattr(self.base_environment, "action_manager", None)

        if action_manager is not None:
            try:
                gripper_action = action_manager.get_term("gripper_action")
                return self._batch_scalar(gripper_action.target_force_n)
            except (AttributeError, KeyError):
                pass

        return self.target_force_n

    def _batch_scalar(self, value) -> Tensor:
        value = self._to_tensor(value)

        if value.ndim == 0:
            value = value.expand(self.num_environments)

        return value.clone()

    def _physical_grasp(
        self,
        grasp_target: Tensor,
        left_tip: Tensor,
        right_tip: Tensor,
        force: Tensor,
    ) -> Tensor:
        finger_line = right_tip - left_tip
        projection = (
            (grasp_target - left_tip) * finger_line
        ).sum(dim=-1) / finger_line.square().sum(dim=-1).clamp_min(1.0e-12)

        closest_point = left_tip + projection.unsqueeze(-1) * finger_line
        radial_error = torch.linalg.vector_norm(
            grasp_target - closest_point,
            dim=-1,
        )

        between_fingertips = (
            (projection >= 0.05)
            & (projection <= 0.95)
            & (radial_error <= 0.03)
        )

        height_tolerance = (
            self.object_size_m[:, 2] / 2.0 - 0.002
        ).clamp_min(0.012)
        left_height_aligned = (
            left_tip[:, 2] - grasp_target[:, 2]
        ).abs() <= height_tolerance
        right_height_aligned = (
            right_tip[:, 2] - grasp_target[:, 2]
        ).abs() <= height_tolerance

        return (
            between_fingertips
            & left_height_aligned
            & right_height_aligned
            & (force[:, 0] >= 0.5)
            & (force[:, 1] >= 0.5)
        )

    def read_state(self) -> dict[str, Tensor]:
        object_asset = self.scene[self.object_asset_name]
        support_asset = self.scene[self.support_asset_name]

        object_position_source = (
            object_asset.data.root_com_pos_w
            if self.use_object_center_of_mass
            else object_asset.data.root_pos_w
        )
        object_quaternion_source = (
            object_asset.data.root_com_quat_w
            if self.use_object_center_of_mass
            else object_asset.data.root_quat_w
        )
        object_position = self._to_tensor(object_position_source)[:, :3]
        support_position = self._to_tensor(support_asset.data.root_pos_w)[:, :3]
        object_velocity = self._to_tensor(object_asset.data.root_lin_vel_w)[:, :3]
        object_angular_velocity = self._to_tensor(
            object_asset.data.root_ang_vel_w
        )[:, :3]

        end_effector, left_tip, right_tip = self._frame_positions()

        joint_position = self._to_tensor(self.robot.data.joint_pos)
        joint_velocity = self._to_tensor(self.robot.data.joint_vel)
        gripper_position = joint_position[:, self.gripper_joint_ids]

        gripper_open_target = torch.full_like(
            gripper_position,
            float(self.base_environment.cfg.gripper_open_val),
        )
        gripper_open = torch.isclose(
            gripper_position,
            gripper_open_target,
            atol=0.002,
            rtol=0.0,
        ).all(dim=-1)

        force = torch.stack(
            (
                self._contact_force("left_finger_contact"),
                self._contact_force("right_finger_contact"),
            ),
            dim=-1,
        )

        grasp_target = oriented_grasp_target(
            object_position,
            self._to_tensor(object_quaternion_source),
            self.object_size_m[:, 2],
            self.grasp_height_ratio,
            self.object_local_up_axis,
        )

        physical_grasp = self._physical_grasp(
            grasp_target,
            left_tip,
            right_tip,
            force,
        )

        return {
            "object_position": object_position,
            "support_position": support_position,
            "end_effector": end_effector,
            "left_tip": left_tip,
            "right_tip": right_tip,
            "object_quaternion": self._to_tensor(object_quaternion_source),
            "support_quaternion": self._to_tensor(support_asset.data.root_quat_w),
            "arm_position": joint_position[:, self.arm_joint_ids],
            "arm_velocity": joint_velocity[:, self.arm_joint_ids],
            "gripper_position": gripper_position,
            "gripper_open": gripper_open,
            "object_velocity": object_velocity,
            "object_angular_velocity": object_angular_velocity,
            "object_speed": object_velocity.norm(dim=-1),
            "force": force,
            "grasp_target": grasp_target,
            "physical_grasp": physical_grasp,
        }

    def reach_observation(
        self,
        state=None,
        object_position=None,
        support_position=None,
        target_position=None,
    ) -> Tensor:
        if state is None:
            state = self.read_state()

        visual_object_position = object_position is not None

        if object_position is None:
            object_position = state["object_position"]
        else:
            object_position = self._to_tensor(object_position)

        if support_position is None:
            support_position = state["support_position"]
        else:
            support_position = self._to_tensor(support_position)

        if target_position is None:
            if visual_object_position:
                target_position = oriented_grasp_target(
                    object_position,
                    state["object_quaternion"],
                    self.object_size_m[:, 2],
                    self.grasp_height_ratio,
                    self.object_local_up_axis,
                )
            else:
                target_position = state["grasp_target"]
        else:
            target_position = self._to_tensor(target_position)

        observation = torch.cat(
            (
                (object_position - support_position) / 0.5,
                (state["end_effector"] - target_position) / 0.5,
                (state["left_tip"] - target_position) / 0.1,
                (state["right_tip"] - target_position) / 0.1,
                state["object_quaternion"],
                state["support_quaternion"],
                state["arm_position"] / 3.0,
                state["arm_velocity"] / 2.0,
                state["gripper_position"] / 0.04,
                self.previous_action,
                state["object_speed"].unsqueeze(-1) / 0.2,
                state["end_effector"],
                state["object_velocity"] / 0.2,
                state["object_angular_velocity"] / 2.0,
                state["gripper_open"].float().unsqueeze(-1),
            ),
            dim=-1,
        )

        return observation.clamp(-10.0, 10.0)

    def skill_observation(
        self,
        state=None,
        object_position=None,
        support_position=None,
    ) -> Tensor:
        if state is None:
            state = self.read_state()

        if object_position is None:
            object_position = state["object_position"]
        else:
            object_position = self._to_tensor(object_position)

        if support_position is None:
            support_position = state["support_position"]
        else:
            support_position = self._to_tensor(support_position)

        force = state["force"]
        force_rate = (
            force - self.previous_force
        ) / max(float(self.base_environment.step_dt), 1.0e-6)
        gripper_gap = state["gripper_position"].sum(dim=-1, keepdim=True)
        target_force = self._read_target_force()

        observation = torch.cat(
            (
                (object_position - support_position) / 0.05,
                (state["end_effector"] - object_position) / 0.05,
                state["object_velocity"] / 0.2,
                state["object_angular_velocity"] / 2.0,
                state["object_quaternion"],
                state["support_quaternion"],
                state["gripper_position"] / 0.04,
                force / 10.0,
                state["arm_position"] / 3.0,
                state["arm_velocity"] / 2.0,
                self.previous_action,
                (self.stable_count / self.stable_steps).unsqueeze(-1),
                (self.step_count / self.episode_steps).unsqueeze(-1),
                self.policy_object_size_m / 0.1,
                gripper_gap / 0.08,
                force.mean(dim=-1, keepdim=True) / 10.0,
                (force[:, :1] - force[:, 1:2]) / 10.0,
                force_rate / 20.0,
                (target_force / self.max_force_n).unsqueeze(-1),
                state["physical_grasp"].float().unsqueeze(-1),
            ),
            dim=-1,
        )

        return observation.clamp(-10.0, 10.0)

    def get_observation(
        self,
        action_name,
        state=None,
        object_position=None,
        support_position=None,
        target_position=None,
    ) -> Tensor:
        if str(action_name).upper() == "REACH":
            return self.reach_observation(
                state=state,
                object_position=object_position,
                support_position=support_position,
                target_position=target_position,
            )

        return self.skill_observation(
            state=state,
            object_position=object_position,
            support_position=support_position,
        )

    def reset_history(self, state=None) -> None:
        if state is None:
            state = self.read_state()

        self.previous_action.zero_()
        self.previous_force.copy_(state["force"])
        self.step_count.zero_()
        self.stable_count.zero_()

    def set_skill_progress(self, step_count, stable_count) -> None:
        self.step_count.copy_(self._batch_scalar(step_count))
        self.stable_count.copy_(self._batch_scalar(stable_count))

    def update_history(
        self,
        previous_action,
        previous_state,
        stable_count=None,
        target_force_n=None,
    ) -> None:
        previous_action = self._to_tensor(previous_action).clamp(-1.0, 1.0)
        self.previous_action.copy_(previous_action)
        self.previous_force.copy_(previous_state["force"])
        self.step_count.add_(1.0)

        if stable_count is not None:
            self.stable_count.copy_(self._batch_scalar(stable_count))

        if target_force_n is not None:
            self.target_force_n.copy_(self._batch_scalar(target_force_n))
