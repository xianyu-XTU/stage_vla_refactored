from dataclasses import dataclass, replace

from task.place_in_bin import BIN_ACTION_SEQUENCE


@dataclass(frozen=True)
class CarrotTaskPreset:
    name: str
    description: str
    object_indices: tuple[int, ...]
    action_sequence: tuple[str, ...]
    completion: str

    def __post_init__(self):
        if not self.object_indices:
            raise ValueError("A carrot task must select at least one object")
        if len(set(self.object_indices)) != len(self.object_indices):
            raise ValueError("A carrot task cannot select an object twice")
        if any(index not in {0, 1, 2} for index in self.object_indices):
            raise ValueError("Carrot indices must lie in [0, 2]")
        if not self.action_sequence:
            raise ValueError("A carrot task needs at least one action")
        if self.completion not in {"holding", "inside_basket"}:
            raise ValueError("Unsupported carrot task completion mode")


CARROT_TASK_PRESETS = {
    "pick-one": CarrotTaskPreset(
        name="pick-one",
        description="Pick one selected carrot and hold it above the table",
        object_indices=(0,),
        action_sequence=BIN_ACTION_SEQUENCE[:3],
        completion="holding",
    ),
    "move-one": CarrotTaskPreset(
        name="move-one",
        description="Pick one selected carrot and carry it above the basket",
        object_indices=(0,),
        action_sequence=BIN_ACTION_SEQUENCE[:4],
        completion="holding",
    ),
    "place-one": CarrotTaskPreset(
        name="place-one",
        description="Place one selected carrot inside the basket",
        object_indices=(0,),
        action_sequence=BIN_ACTION_SEQUENCE,
        completion="inside_basket",
    ),
    "place-two": CarrotTaskPreset(
        name="place-two",
        description="Place two carrots inside the basket",
        object_indices=(0, 1),
        action_sequence=BIN_ACTION_SEQUENCE,
        completion="inside_basket",
    ),
    "place-three": CarrotTaskPreset(
        name="place-three",
        description="Place all three carrots inside the basket",
        object_indices=(0, 1, 2),
        action_sequence=BIN_ACTION_SEQUENCE,
        completion="inside_basket",
    ),
    "place-three-reverse": CarrotTaskPreset(
        name="place-three-reverse",
        description="Place all three carrots in reverse pickup order",
        object_indices=(2, 1, 0),
        action_sequence=BIN_ACTION_SEQUENCE,
        completion="inside_basket",
    ),
}


def get_carrot_task_preset(name, carrot_number=1) -> CarrotTaskPreset:
    try:
        preset = CARROT_TASK_PRESETS[str(name)]
    except KeyError as error:
        choices = ", ".join(CARROT_TASK_PRESETS)
        raise ValueError(f"Unknown carrot task {name!r}. Available: {choices}") from error

    carrot_index = int(carrot_number) - 1
    if carrot_index not in {0, 1, 2}:
        raise ValueError("carrot_number must be 1, 2, or 3")

    if len(preset.object_indices) == 1:
        preset = replace(preset, object_indices=(carrot_index,))
    elif carrot_index != 0:
        raise ValueError("--carrot only applies to single-carrot tasks")
    return preset


__all__ = [
    "CARROT_TASK_PRESETS",
    "CarrotTaskPreset",
    "get_carrot_task_preset",
]
