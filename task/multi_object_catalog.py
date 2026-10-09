from dataclasses import dataclass


@dataclass(frozen=True)
class ObjectPlacement:
    object_name: str
    target_bin: str
    slot_xy_m: tuple[float, float]

    def __post_init__(self):
        if self.target_bin not in {"left", "right"}:
            raise ValueError("target_bin must be 'left' or 'right'")
        if len(self.slot_xy_m) != 2:
            raise ValueError("slot_xy_m must contain x and y")


@dataclass(frozen=True)
class MultiObjectTask:
    name: str
    instruction: str
    description: str
    scene_objects: tuple[str, ...]
    placements: tuple[ObjectPlacement, ...]

    def __post_init__(self):
        if len(self.scene_objects) != 3:
            raise ValueError("The first multi-object scene contains three objects")
        if len(set(self.scene_objects)) != len(self.scene_objects):
            raise ValueError("Scene objects must be unique")
        placement_names = tuple(item.object_name for item in self.placements)
        if len(set(placement_names)) != len(placement_names):
            raise ValueError("A task cannot place the same object twice")
        unknown = set(placement_names) - set(self.scene_objects)
        if unknown:
            raise ValueError(f"Task places unknown objects: {sorted(unknown)}")


SCENE_OBJECTS = (
    "tomato_soup_can",
    "sugar_box",
    "large_clamp",
)

MULTI_OBJECT_TASKS = {
    "sort-grocery-tool": MultiObjectTask(
        name="sort-grocery-tool",
        instruction="Put the tomato can and sugar box in the left basket, and the clamp in the right basket.",
        description="Semantic category sorting into two baskets",
        scene_objects=SCENE_OBJECTS,
        placements=(
            ObjectPlacement("tomato_soup_can", "left", (0.0, -0.075)),
            ObjectPlacement("large_clamp", "right", (0.0, 0.0)),
            ObjectPlacement("sugar_box", "left", (0.0, 0.075)),
        ),
    ),
    "clean-table-left": MultiObjectTask(
        name="clean-table-left",
        instruction="Put every object on the table into the left basket.",
        description="Exhaustive table cleanup with one destination",
        scene_objects=SCENE_OBJECTS,
        placements=(
            ObjectPlacement("tomato_soup_can", "left", (0.0, -0.090)),
            ObjectPlacement("sugar_box", "left", (0.0, 0.0)),
            ObjectPlacement("large_clamp", "left", (0.0, 0.090)),
        ),
    ),
    "select-groceries": MultiObjectTask(
        name="select-groceries",
        instruction="Put only the tomato can and sugar box in the right basket; leave the clamp on the table.",
        description="Selective manipulation with a distractor object",
        scene_objects=SCENE_OBJECTS,
        placements=(
            ObjectPlacement("sugar_box", "right", (-0.070, 0.0)),
            ObjectPlacement("tomato_soup_can", "right", (0.0, -0.075)),
        ),
    ),
    "pack-in-order": MultiObjectTask(
        name="pack-in-order",
        instruction="First place the clamp, then the sugar box, then the tomato can in the right basket.",
        description="Instruction ordering with a shared destination",
        scene_objects=SCENE_OBJECTS,
        placements=(
            ObjectPlacement("large_clamp", "right", (0.0, -0.090)),
            ObjectPlacement("sugar_box", "right", (-0.070, 0.0)),
            ObjectPlacement("tomato_soup_can", "right", (-0.070, 0.090)),
        ),
    ),
    "cross-sort": MultiObjectTask(
        name="cross-sort",
        instruction="Put the clamp and tomato can in the right basket and the sugar box in the left basket.",
        description="Alternating destinations and non-spatial execution order",
        scene_objects=SCENE_OBJECTS,
        placements=(
            ObjectPlacement("large_clamp", "right", (0.0, -0.075)),
            ObjectPlacement("sugar_box", "left", (0.0, 0.0)),
            ObjectPlacement("tomato_soup_can", "right", (-0.070, 0.075)),
        ),
    ),
}


def get_multi_object_task(name: str) -> MultiObjectTask:
    key = str(name).strip().lower()
    try:
        return MULTI_OBJECT_TASKS[key]
    except KeyError as error:
        choices = ", ".join(MULTI_OBJECT_TASKS)
        raise ValueError(f"Unknown multi-object task {name!r}. Available: {choices}") from error


__all__ = [
    "MULTI_OBJECT_TASKS",
    "MultiObjectTask",
    "ObjectPlacement",
    "SCENE_OBJECTS",
    "get_multi_object_task",
]
