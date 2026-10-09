"""Validated data contracts shared by vision backends and action routing."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Detection:
    label: str
    position_xyz_m: tuple[float, float, float]
    yaw_rad: float
    confidence: float
    class_name: str | None = None
    instance_id: str | None = None

    def validate(self) -> None:
        if not self.label or self.label.strip() != self.label:
            raise ValueError("Detection label must be a non-empty trimmed string")
        if self.class_name is not None and (
            not self.class_name or self.class_name.strip() != self.class_name
        ):
            raise ValueError("Detection class_name must be non-empty when provided")
        if self.instance_id is not None and (
            not self.instance_id or self.instance_id.strip() != self.instance_id
        ):
            raise ValueError("Detection instance_id must be non-empty when provided")

        values = (*self.position_xyz_m, self.yaw_rad, self.confidence)

        if len(self.position_xyz_m) != 3:
            raise ValueError("Detection position must contain x, y and z")

        if not all(isfinite(float(value)) for value in values):
            raise ValueError("Detection contains NaN or Inf")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1")

    @property
    def category(self) -> str:
        return self.label if self.class_name is None else self.class_name


@dataclass(frozen=True)
class SceneState:
    """All detections from one frame, independent of a specific task."""

    detections: tuple[Detection, ...]
    held_label: str | None = None
    frame_id: str | None = None
    timestamp_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "detections", tuple(self.detections))
        self.validate()

    def validate(self) -> None:
        labels = []
        for detection in self.detections:
            if not isinstance(detection, Detection):
                raise TypeError("SceneState detections must be Detection instances")
            detection.validate()
            labels.append(detection.label)

        if len(labels) != len(set(labels)):
            raise ValueError("SceneState contains duplicate detection labels")
        if self.held_label is not None and not str(self.held_label).strip():
            raise ValueError("held_label must be non-empty when provided")
        if self.frame_id is not None and (
            not self.frame_id or self.frame_id.strip() != self.frame_id
        ):
            raise ValueError("frame_id must be a non-empty trimmed string")
        if self.timestamp_s is not None and not isfinite(float(self.timestamp_s)):
            raise ValueError("timestamp_s must be finite")

    def by_label(self) -> dict[str, Detection]:
        return {detection.label: detection for detection in self.detections}

    def by_class(self) -> dict[str, tuple[Detection, ...]]:
        grouped = {}
        for detection in self.detections:
            grouped.setdefault(detection.category, []).append(detection)
        return {
            class_name: tuple(instances)
            for class_name, instances in grouped.items()
        }

    def detection(self, label: str) -> Detection:
        try:
            return self.by_label()[str(label)]
        except KeyError as error:
            raise KeyError(f"SceneState has no detection for {label!r}") from error

    def require(self, labels: Sequence[str]) -> tuple[Detection, ...]:
        indexed = self.by_label()
        missing = [label for label in labels if label not in indexed]
        if missing:
            raise ValueError(f"Missing required detections: {missing}")
        return tuple(indexed[label] for label in labels)


@dataclass(frozen=True)
class SceneDetection:
    object_detection: Detection
    support_detection: Detection

    def validate(self) -> None:
        self.object_detection.validate()
        self.support_detection.validate()

        if self.object_detection.label == self.support_detection.label:
            raise ValueError("Object and support labels must be different")

    @property
    def detections(self) -> tuple[Detection, Detection]:
        return (self.object_detection, self.support_detection)

    def as_scene_state(
        self,
        *,
        held_label: str | None = None,
        frame_id: str | None = None,
        timestamp_s: float | None = None,
    ) -> SceneState:
        self.validate()
        return SceneState(
            self.detections,
            held_label=held_label,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
        )


@dataclass(frozen=True)
class VisionStateAdapter:
    """Resolve full-scene detections into object and support policy roles."""

    object_label: str
    support_label: str

    def __post_init__(self) -> None:
        object_label = str(self.object_label).strip()
        support_label = str(self.support_label).strip()
        if not object_label or not support_label:
            raise ValueError("Object and support labels cannot be empty")
        if object_label == support_label:
            raise ValueError("Object and support labels must be different")
        object.__setattr__(self, "object_label", object_label)
        object.__setattr__(self, "support_label", support_label)

    def from_detections(self, detections: Iterable[Detection]) -> SceneDetection:
        scene = SceneState(tuple(detections))
        object_detection, support_detection = scene.require(
            (self.object_label, self.support_label)
        )
        result = SceneDetection(object_detection, support_detection)
        result.validate()
        return result
