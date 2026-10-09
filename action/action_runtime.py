from importlib import import_module
from pathlib import Path

import torch
from torch import Tensor

from action.action_list import (
    get_action_binding,
    get_robot_binding,
    normalize_action_name,
    normalize_robot_name,
)


ACTION_ROOT = Path(__file__).resolve().parent


def load_reference(reference: str):
    module_name, separator, object_name = reference.partition(":")

    if not separator:
        raise ValueError(f"Invalid reference: {reference!r}")

    module = import_module(module_name)
    return getattr(module, object_name)


class ActionRuntime:
    def __init__(
        self,
        environment,
        robot_name="franka",
        device=None,
        controller_options=None,
        action_provider=None,
        **observation_options,
    ) -> None:
        self.environment = environment
        self.robot_name = normalize_robot_name(robot_name)
        self.robot_binding = get_robot_binding(self.robot_name)

        base_environment = getattr(environment, "unwrapped", environment)

        if device is None:
            device = getattr(base_environment, "device", None)

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        observation_class = load_reference(
            self.robot_binding["observation"]
        )
        controller_class = load_reference(
            self.robot_binding["controller"]
        )

        self.state_reader = observation_class(
            environment,
            device=self.device,
            **observation_options,
        )
        self.controller = controller_class(
            environment,
            device=self.device,
            **(controller_options or {}),
        )
        self.action_provider = action_provider

        self.policies = {}
        self.history_initialized = False
        self.last_action = None
        self.last_command = None

    @property
    def available_actions(self) -> tuple[str, ...]:
        return tuple(self.robot_binding["actions"])

    def get_policy(self, action_name):
        action_name = normalize_action_name(action_name)

        if action_name not in self.policies:
            binding = get_action_binding(action_name, self.robot_name)
            policy_class = load_reference(binding["policy"])
            weight_path = (ACTION_ROOT / binding["weight"]).resolve()

            policy = policy_class(
                weight_path=weight_path,
                device=self.device,
            )
            policy.eval()
            self.policies[action_name] = policy

        return self.policies[action_name]

    def get_network_class(self, action_name):
        binding = get_action_binding(action_name, self.robot_name)
        return load_reference(binding["network"])

    def reset(self, state=None) -> None:
        self.state_reader.reset_history(state)
        self.history_initialized = True
        self.last_action = None
        self.last_command = None

    def _prepare_state(self, state=None):
        if state is None:
            state = self.state_reader.read_state()

        if not self.history_initialized:
            self.state_reader.reset_history(state)
            self.history_initialized = True

        return state

    def observe(
        self,
        action_name,
        state=None,
        object_position=None,
        support_position=None,
        target_position=None,
    ) -> Tensor:
        state = self._prepare_state(state)

        return self.state_reader.get_observation(
            action_name,
            state=state,
            object_position=object_position,
            support_position=support_position,
            target_position=target_position,
        )

    def predict(
        self,
        action_name,
        observation=None,
        state=None,
        object_position=None,
        support_position=None,
        target_position=None,
    ) -> Tensor:
        action_name = normalize_action_name(action_name)
        binding = get_action_binding(action_name, self.robot_name)

        if observation is None:
            state = self._prepare_state(state)
            observation = self.observe(
                action_name,
                state=state,
                object_position=object_position,
                support_position=support_position,
                target_position=target_position,
            )
        else:
            observation = torch.as_tensor(
                observation,
                dtype=torch.float32,
                device=self.device,
            )

        if self.action_provider is not None and state is None:
            state = self._prepare_state()

        if observation.ndim != 2:
            raise ValueError("Observation must have shape [batch_size, features]")

        if observation.shape[1] != binding["observation_dim"]:
            raise ValueError(
                f"{action_name} observation needs "
                f"{binding['observation_dim']} features"
            )

        with torch.inference_mode():
            if self.action_provider is None:
                action = self.get_policy(action_name)(observation)
            else:
                action = self.action_provider.predict(
                    action_name,
                    state,
                    self.controller.translation_limits_m[action_name],
                )

        action = torch.as_tensor(
            action,
            dtype=torch.float32,
            device=self.device,
        )
        if action.shape != (observation.shape[0], 5):
            raise ValueError(
                f"{action_name} action must have shape "
                f"[{observation.shape[0]}, 5]"
            )

        self.last_action = action
        return action

    def command(
        self,
        action_name,
        observation=None,
        state=None,
        object_position=None,
        support_position=None,
        target_position=None,
    ) -> Tensor:
        action = self.predict(
            action_name,
            observation=observation,
            state=state,
            object_position=object_position,
            support_position=support_position,
            target_position=target_position,
        )
        command = self.controller.to_isaac_action(
            action_name,
            action,
            state=state,
        )
        self.last_command = command
        return command

    def step(
        self,
        action_name,
        observation=None,
        state=None,
        stable_count=None,
        target_force_n=None,
        object_position=None,
        support_position=None,
        target_position=None,
    ):
        state = self._prepare_state(state)
        action = self.predict(
            action_name,
            observation=observation,
            state=state,
            object_position=object_position,
            support_position=support_position,
            target_position=target_position,
        )
        command = self.controller.to_isaac_action(
            action_name,
            action,
            state=state,
        )
        environment_output = self.environment.step(command)

        self.state_reader.update_history(
            previous_action=action,
            previous_state=state,
            stable_count=stable_count,
            target_force_n=target_force_n,
        )

        self.last_action = action
        self.last_command = command
        return environment_output

    def unload(self, action_name=None) -> None:
        if action_name is None:
            self.policies.clear()
            return

        action_name = normalize_action_name(action_name)
        self.policies.pop(action_name, None)
