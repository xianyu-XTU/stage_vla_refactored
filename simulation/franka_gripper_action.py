from dataclasses import MISSING

import torch

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass


def _to_tensor(value, device):
    if hasattr(value, "torch"):
        value = value.torch

    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _net_force(sensor, num_environments, device):
    force_vectors = _to_tensor(sensor.data.net_forces_w, device)
    force = torch.linalg.vector_norm(force_vectors, dim=-1)

    if force.ndim == 1:
        return force

    return force.reshape(num_environments, -1).amax(dim=-1)


class FrankaGripperAction(ActionTerm):
    def __init__(self, cfg, environment) -> None:
        super().__init__(cfg, environment)
        self.joint_ids, self.joint_names = self._asset.find_joints(
            cfg.joint_names,
            preserve_order=True,
        )

        if len(self.joint_ids) != 2:
            raise ValueError("Franka gripper needs exactly two finger joints")

        self.left_sensor = environment.scene[cfg.left_sensor_name]
        self.right_sensor = environment.scene[cfg.right_sensor_name]
        self._raw_actions = torch.zeros(
            (self.num_envs, 1),
            dtype=torch.float32,
            device=self.device,
        )
        self._processed_actions = torch.full(
            (self.num_envs, 2),
            float(cfg.open_position_m),
            dtype=torch.float32,
            device=self.device,
        )
        self._target_force_n = torch.full(
            (self.num_envs,),
            float(cfg.initial_force_n),
            dtype=torch.float32,
            device=self.device,
        )
        self._measured_force_n = torch.zeros(
            (self.num_envs, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self._object_width_m = float(cfg.object_width_m)
        self._max_compression_m = float(cfg.max_compression_m)
        self._initial_force_n = float(cfg.initial_force_n)
        # [STAGE_LIGHT_GRIP_V2]
        _env_init_f = __import__("os").environ.get("STAGE_GRIP_INITIAL_FORCE")
        _env_min_f = __import__("os").environ.get("STAGE_GRIP_MIN_FORCE")
        _env_comp = __import__("os").environ.get("STAGE_GRIP_MAX_COMP")
        if _env_init_f is not None:
            self._initial_force_n = float(_env_init_f)
            self.cfg.initial_force_n = float(_env_init_f)
            if _env_min_f is None and self._initial_force_n < float(self.cfg.min_force_n):
                self.cfg.min_force_n = self._initial_force_n
        if _env_min_f is not None:
            self.cfg.min_force_n = float(_env_min_f)
        if _env_comp is not None:
            self._max_compression_m = float(_env_comp)
            self.cfg.max_compression_m = float(_env_comp)
        if any(v is not None for v in (_env_init_f, _env_min_f, _env_comp)):
            print(
                f"[LIGHT-GRIP-V2] initial={self._initial_force_n:.2f}N min={float(self.cfg.min_force_n):.2f}N "
                f"max_comp={self._max_compression_m:.4f}m",
                flush=True,
            )

        # [STAGE_GRIP_COUPLE_ENV]
        _env_couple = __import__("os").environ.get("STAGE_GRIP_COUPLE")
        if _env_couple is not None:
            self.cfg.couple_finger_targets = bool(int(float(_env_couple)))
            print(
                f"[GRIP-COUPLE] couple_finger_targets={self.cfg.couple_finger_targets}",
                flush=True,
            )

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self):
        return self._raw_actions

    @property
    def processed_actions(self):
        return self._processed_actions

    @property
    def target_force_n(self):
        return self._target_force_n.clone()

    def configure_object(
        self,
        *,
        object_width_m,
        max_compression_m,
        initial_force_n,
    ) -> None:
        object_width_m = float(object_width_m)
        max_compression_m = float(max_compression_m)
        initial_force_n = float(initial_force_n)
        if not 0.0 < object_width_m <= 0.080:
            raise ValueError("Object grasp width must lie in (0, 0.080]")
        if not 0.0 <= max_compression_m < object_width_m / 2.0:
            raise ValueError("Object compression is incompatible with grasp width")
        if not float(self.cfg.min_force_n) <= initial_force_n <= float(
            self.cfg.max_force_n
        ):
            raise ValueError("Initial grip force lies outside configured limits")
        self._object_width_m = object_width_m
        self._max_compression_m = max_compression_m
        self._initial_force_n = initial_force_n
        self._target_force_n.fill_(initial_force_n)

    def process_actions(self, actions) -> None:
        actions = torch.as_tensor(
            actions,
            dtype=torch.float32,
            device=self.device,
        )

        if actions.shape != (self.num_envs, 1):
            raise ValueError("Gripper action must have shape [num_envs, 1]")

        self._raw_actions.copy_(actions)
        grip = actions[:, 0].clamp(-1.0, 1.0)

        measured_force = torch.stack(
            (
                _net_force(
                    self.left_sensor,
                    self.num_envs,
                    self.device,
                ),
                _net_force(
                    self.right_sensor,
                    self.num_envs,
                    self.device,
                ),
            ),
            dim=-1,
        )
        self._measured_force_n.copy_(measured_force)

        closure = (-grip).clamp(0.0, 1.0)
        target_force = (
            self._initial_force_n
            + closure * float(self.cfg.residual_force_range_n)
        ).clamp(
            float(self.cfg.min_force_n),
            float(self.cfg.max_force_n),
        )
        self._target_force_n.copy_(target_force)

        grasp_width = self._object_width_m
        minimum_joint = max(
            float(self.cfg.joint_min_m),
            grasp_width / 2.0 - self._max_compression_m,
        )
        contact_joint = min(
            float(self.cfg.joint_max_m),
            grasp_width / 2.0 + float(self.cfg.jaw_clearance_m),
        )
        if self.cfg.couple_finger_targets:
            current_joint = self._processed_actions.mean(
                dim=-1,
                keepdim=True,
            ).clamp(minimum_joint, contact_joint)
            force_error = (
                target_force.unsqueeze(-1)
                - measured_force.mean(dim=-1, keepdim=True)
            )
            joint_delta = (
                -float(self.cfg.feedback_gain_m_per_n) * force_error
            ).clamp(
                -float(self.cfg.max_step_m),
                float(self.cfg.max_step_m),
            )
            close_target = (current_joint + joint_delta).clamp(
                minimum_joint,
                contact_joint,
            ).expand_as(self._processed_actions).clone()
        else:
            current_joint = self._processed_actions.clamp(
                minimum_joint,
                contact_joint,
            )
            force_error = target_force.unsqueeze(-1) - measured_force
            joint_delta = (
                -float(self.cfg.feedback_gain_m_per_n) * force_error
            ).clamp(
                -float(self.cfg.max_step_m),
                float(self.cfg.max_step_m),
            )
            close_target = (current_joint + joint_delta).clamp(
                minimum_joint,
                contact_joint,
            )
        open_target = torch.full_like(
            close_target,
            float(self.cfg.open_position_m),
        )
        self._processed_actions.copy_(
            torch.where(grip[:, None] > 0.0, open_target, close_target)
        )

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(
            target=self._processed_actions,
            joint_ids=self.joint_ids,
        )

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)

        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = float(
            self.cfg.open_position_m
        )
        self._target_force_n[env_ids] = float(
            self._initial_force_n
        )
        self._measured_force_n[env_ids] = 0.0


@configclass
class FrankaGripperActionCfg(ActionTermCfg):
    class_type: type[FrankaGripperAction] = FrankaGripperAction
    joint_names: list[str] = MISSING
    left_sensor_name: str = "left_finger_contact"
    right_sensor_name: str = "right_finger_contact"
    object_width_m: float = 0.040
    object_mass_kg: float = 0.050
    jaw_clearance_m: float = 0.002
    max_compression_m: float = 0.004
    joint_min_m: float = 0.0
    joint_max_m: float = 0.040
    open_position_m: float = 0.040
    initial_force_n: float = 5.0
    min_force_n: float = 5.0
    max_force_n: float = 40.0
    residual_force_range_n: float = 0.1
    feedback_gain_m_per_n: float = 0.0002
    max_step_m: float = 0.001
    couple_finger_targets: bool = False
