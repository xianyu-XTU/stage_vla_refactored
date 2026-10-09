from interfaces import PlacementMode
from orchestration import TaskPlanner


class StageVLAAgent:
    def __init__(self, planner=None) -> None:
        self.planner = planner or TaskPlanner()

    def prepare(self, command, available_object_labels=()):
        return self.planner.prepare(command, available_object_labels)

    def create_two_cube_task(
        self,
        action_interface,
        command,
        vision_runtime=None,
        config=None,
    ):
        return self.create_stack_task(
            action_interface,
            command,
            vision_runtime=vision_runtime,
            config=config,
        )

    def create_stack_task(
        self,
        action_interface,
        command,
        vision_runtime=None,
        config=None,
    ):
        state_reader = action_interface.runtime.state_reader
        object_label = getattr(
            state_reader,
            "object_label",
            state_reader.object_asset_name,
        )
        support_label = getattr(
            state_reader,
            "support_label",
            state_reader.support_asset_name,
        )
        available = (
            object_label,
            support_label,
        )
        prepared = self.prepare(command, available)

        if len(prepared.plan.execution_relations) != 1:
            raise ValueError(
                "The current IsaacLab scene supports one stack relation per run"
            )

        relation = prepared.plan.execution_relations[0]
        if relation.placement_mode is not PlacementMode.ON_TOP:
            raise ValueError(
                "The current IsaacLab scene only supports stacking on top"
            )
        expected = (
            object_label,
            support_label,
        )
        actual = (relation.object_label, relation.support_label)
        if actual != expected:
            raise ValueError(
                f"This scene can execute {expected[0]} on {expected[1]}, "
                f"not {actual[0]} on {actual[1]}"
            )

        task_factory = getattr(
            action_interface,
            "stack_task",
            action_interface.two_cube_stack_task,
        )
        task = task_factory(
            vision_runtime=vision_runtime,
            config=config,
            action_sequence=prepared.action_names,
            relation=relation,
        )
        return prepared, task

