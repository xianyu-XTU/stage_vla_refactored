from collections.abc import Mapping

import torch

from action.action_list import normalize_action_name
from action.action_runtime import ActionRuntime


class ActionInterface:
    def __init__(self, runtime: ActionRuntime) -> None:
        self.runtime = runtime

    def _parse_request(self, request) -> dict:
        if isinstance(request, str):
            request = {"action": request}

        if not isinstance(request, Mapping):
            raise TypeError("Action request must be a string or mapping")

        if "action" not in request:
            raise ValueError("Action request needs an 'action' field")

        parsed = dict(request)
        parsed["action"] = normalize_action_name(parsed["action"])
        return parsed

    def _check_scene_objects(self, request: dict) -> tuple[str, str]:
        reader = self.runtime.state_reader
        object_name = request.get("object", reader.object_label)
        target_name = request.get("target", reader.support_label)

        if object_name != reader.object_label:
            raise ValueError(
                f"Runtime object is {reader.object_label!r}, "
                f"not {object_name!r}"
            )

        if target_name != reader.support_label:
            raise ValueError(
                f"Runtime target is {reader.support_label!r}, "
                f"not {target_name!r}"
            )

        return object_name, target_name

    def _prepare_observation(self, request: dict):
        observation = request.get("observation")
        state = request.get("state")

        if observation is not None:
            if state is None and self.runtime.action_provider is not None:
                state = self.runtime.state_reader.read_state()
            observation = torch.as_tensor(
                observation,
                dtype=torch.float32,
                device=self.runtime.device,
            )
            return observation, state

        if state is None:
            state = self.runtime.state_reader.read_state()

        observation = self.runtime.observe(
            request["action"],
            state=state,
            object_position=request.get("object_position"),
            support_position=request.get("support_position"),
            target_position=request.get("target_position"),
        )
        return observation, state

    def test(self, request) -> dict:
        request = self._parse_request(request)
        object_name, target_name = self._check_scene_objects(request)
        observation, state = self._prepare_observation(request)

        policy_action = self.runtime.predict(
            request["action"],
            observation=observation,
        )
        isaac_action = self.runtime.controller.to_isaac_action(
            request["action"],
            policy_action,
            state=state,
        )

        self.runtime.last_action = policy_action
        self.runtime.last_command = isaac_action

        return {
            "action": request["action"],
            "object": object_name,
            "target": target_name,
            "observation": observation,
            "policy_action": policy_action,
            "isaac_action": isaac_action,
            "environment_output": None,
        }

    def execute(self, request) -> dict:
        request = self._parse_request(request)
        object_name, target_name = self._check_scene_objects(request)
        observation, state = self._prepare_observation(request)

        environment_output = self.runtime.step(
            request["action"],
            observation=observation,
            state=state,
            stable_count=request.get("stable_count"),
            target_force_n=request.get("target_force_n"),
        )

        return {
            "action": request["action"],
            "object": object_name,
            "target": target_name,
            "observation": observation,
            "policy_action": self.runtime.last_action,
            "isaac_action": self.runtime.last_command,
            "environment_output": environment_output,
        }

    def two_cube_stack_task(
        self,
        vision_runtime=None,
        config=None,
        action_sequence=None,
        relation=None,
    ):
        from task.two_cube_stack import TwoCubeStackTask

        return TwoCubeStackTask(
            self,
            vision_runtime=vision_runtime,
            config=config,
            action_sequence=action_sequence,
            relation=relation,
        )

    def stack_task(
        self,
        vision_runtime=None,
        config=None,
        action_sequence=None,
        relation=None,
    ):
        return self.two_cube_stack_task(
            vision_runtime=vision_runtime,
            config=config,
            action_sequence=action_sequence,
            relation=relation,
        )
