from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol


class PlacementMode(str, Enum):
    ON_TOP = "on_top"
    INSIDE = "inside"


@dataclass(frozen=True)
class StackRelation:
    object_label: str
    support_label: str
    placement_mode: PlacementMode = PlacementMode.ON_TOP

    def __post_init__(self) -> None:
        object_label = str(self.object_label).strip().lower()
        support_label = str(self.support_label).strip().lower()

        if not object_label or not support_label:
            raise ValueError("Object and support labels cannot be empty")
        if object_label == support_label:
            raise ValueError("Object and support must be different")

        object.__setattr__(self, "object_label", object_label)
        object.__setattr__(self, "support_label", support_label)
        object.__setattr__(
            self,
            "placement_mode",
            PlacementMode(self.placement_mode),
        )


def _execution_order(
    relations: tuple[StackRelation, ...],
) -> tuple[StackRelation, ...]:
    dependencies = {index: set() for index in range(len(relations))}

    for index, relation in enumerate(relations):
        for other_index, other in enumerate(relations):
            if (
                index != other_index
                and relation.support_label == other.object_label
            ):
                dependencies[index].add(other_index)

    remaining = set(range(len(relations)))
    ordered = []

    while remaining:
        ready = [
            index
            for index in sorted(remaining)
            if not dependencies[index] & remaining
        ]
        if not ready:
            raise ValueError("Stack relations contain a dependency cycle")

        for index in ready:
            ordered.append(relations[index])
            remaining.remove(index)

    return tuple(ordered)


@dataclass(frozen=True)
class TaskPlan:
    relations: tuple[StackRelation, ...]
    source_text: str = ""

    def __post_init__(self) -> None:
        relations = tuple(self.relations)
        if not relations:
            raise ValueError("Task plan must contain at least one relation")
        if len(relations) != len(set(relations)):
            raise ValueError("Task plan contains duplicate relations")

        _execution_order(relations)
        object.__setattr__(self, "relations", relations)

    @property
    def execution_relations(self) -> tuple[StackRelation, ...]:
        return _execution_order(self.relations)


@dataclass(frozen=True)
class ActionToken:
    relation_index: int
    action_name: str
    object_label: str
    support_label: str

    def __post_init__(self) -> None:
        if self.relation_index < 0:
            raise ValueError("relation_index must be non-negative")
        object.__setattr__(
            self,
            "action_name",
            str(self.action_name).strip().upper(),
        )


@dataclass(frozen=True)
class LanguageRequest:
    text: str
    available_object_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Language instruction cannot be empty")
        object.__setattr__(
            self,
            "available_object_labels",
            tuple(str(label).strip().lower() for label in self.available_object_labels),
        )


@dataclass(frozen=True)
class LanguageResult:
    plan: TaskPlan
    provider: str
    diagnostics: Mapping[str, object] = field(default_factory=dict)


class LanguageProvider(Protocol):
    name: str

    def interpret(self, request: LanguageRequest) -> LanguageResult: ...

