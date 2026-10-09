"""Replaceable recognition boundary between RGB-D sensors and task code."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Protocol, Sequence

from vision.camera.isaac_camera_reader import CameraCalibration
from vision.detector.color_depth_detector import ColorDepthDetector
from vision.detector.learned_rgbd_detector import LearnedRGBDDetector
from vision.state import Detection, SceneState


@dataclass(frozen=True)
class VisionFrame:
    rgb: object
    depth_m: object | None = None
    calibration: CameraCalibration | None = None
    frame_id: str | None = None
    timestamp_s: float | None = None

    def validate(self) -> None:
        if self.rgb is None:
            raise ValueError("VisionFrame requires RGB data")
        if self.frame_id is not None and (
            not self.frame_id or self.frame_id.strip() != self.frame_id
        ):
            raise ValueError("frame_id must be a non-empty trimmed string")
        if self.timestamp_s is not None and not isfinite(float(self.timestamp_s)):
            raise ValueError("timestamp_s must be finite")
        if self.calibration is not None:
            self.calibration.validate()


@dataclass(frozen=True)
class RecognitionRequest:
    frame: VisionFrame
    candidate_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        labels = tuple(str(label).strip() for label in self.candidate_labels)
        object.__setattr__(self, "candidate_labels", labels)
        self.validate()

    def validate(self) -> None:
        self.frame.validate()
        if any(not label for label in self.candidate_labels):
            raise ValueError("candidate_labels cannot contain empty labels")
        if len(self.candidate_labels) != len(set(self.candidate_labels)):
            raise ValueError("candidate_labels cannot contain duplicates")


class RecognitionBackend(Protocol):
    name: str

    def detect(self, request: RecognitionRequest) -> Iterable[Detection]: ...


@dataclass(frozen=True)
class RecognitionResult:
    scene: SceneState
    source: str
    diagnostics: dict[str, object]

    @property
    def detections(self) -> tuple[Detection, ...]:
        return self.scene.detections

    def require(self, labels: Sequence[str]) -> tuple[Detection, ...]:
        return self.scene.require(labels)


class ObjectRecognitionModule:
    """Validate and normalize output from a replaceable visual backend."""

    def __init__(
        self,
        backend: RecognitionBackend,
        *,
        confidence_floor=0.0,
        known_labels: Sequence[str] | None = None,
    ) -> None:
        if not callable(getattr(backend, "detect", None)):
            raise TypeError("Recognition backend needs a detect() method")
        if not 0.0 <= float(confidence_floor) <= 1.0:
            raise ValueError("confidence_floor must be between 0 and 1")
        self.backend = backend
        self.confidence_floor = float(confidence_floor)
        self.known_labels = None if known_labels is None else frozenset(known_labels)

    def recognize(
        self,
        frame: VisionFrame,
        *,
        candidate_labels: Sequence[str] = (),
        require_all=False,
        held_label: str | None = None,
    ) -> RecognitionResult:
        request = RecognitionRequest(frame, tuple(candidate_labels))
        source = str(getattr(self.backend, "name", "")).strip()
        if not source:
            raise ValueError("Recognition backend name cannot be empty")

        requested = set(request.candidate_labels)
        accepted = {}
        rejected_low_confidence = []
        for detection in self.backend.detect(request):
            if not isinstance(detection, Detection):
                raise TypeError("Recognition backend must emit Detection instances")
            detection.validate()
            if (
                self.known_labels is not None
                and detection.label not in self.known_labels
                and detection.category not in self.known_labels
            ):
                raise ValueError(
                    f"Unknown detection label or class: {detection.label!r}"
                )
            if (
                requested
                and detection.label not in requested
                and detection.category not in requested
            ):
                continue
            if detection.confidence < self.confidence_floor:
                rejected_low_confidence.append(detection.label)
                continue
            if detection.label in accepted:
                raise ValueError(f"Duplicate detection label: {detection.label}")
            accepted[detection.label] = detection

        scene = SceneState(
            tuple(accepted.values()),
            held_label=held_label,
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
        )
        if require_all:
            scene.require(request.candidate_labels)
        return RecognitionResult(
            scene=scene,
            source=source,
            diagnostics={
                "candidate_labels": request.candidate_labels,
                "rejected_low_confidence": tuple(rejected_low_confidence),
            },
        )


class StaticRecognitionBackend:
    name = "static"

    def __init__(self, detections: Sequence[Detection]) -> None:
        self.detections = tuple(detections)

    def detect(self, request: RecognitionRequest) -> Iterable[Detection]:
        del request
        return self.detections


class ColorDepthRecognitionBackend:
    name = "compact_color_depth"

    def __init__(
        self,
        detector: ColorDepthDetector | None = None,
        default_labels=("cube_2", "cube_1"),
    ) -> None:
        self.detector = detector or ColorDepthDetector()
        self.default_labels = tuple(default_labels)

    def detect(self, request: RecognitionRequest) -> Iterable[Detection]:
        frame = request.frame
        if frame.depth_m is None:
            raise ValueError("Color-depth recognition requires depth_m")
        if frame.calibration is None:
            raise ValueError("Color-depth recognition requires camera calibration")
        labels = request.candidate_labels or self.default_labels
        return self.detector.detect_scene(
            frame.rgb,
            frame.depth_m,
            calibration=frame.calibration,
            labels=labels,
        )


class LearnedRGBDRecognitionBackend:
    name = "learned_rgbd"

    def __init__(self, detector: LearnedRGBDDetector) -> None:
        if not isinstance(detector, LearnedRGBDDetector):
            raise TypeError("detector must be a LearnedRGBDDetector")
        self.detector = detector

    def detect(self, request: RecognitionRequest) -> Iterable[Detection]:
        frame = request.frame
        if frame.depth_m is None:
            raise ValueError("Learned RGB-D recognition requires depth_m")
        unsupported = set(request.candidate_labels) - set(self.detector.labels)
        if unsupported:
            raise ValueError(
                f"Learned RGB-D model does not support labels: {sorted(unsupported)}"
            )
        detections = self.detector.detect_one(frame.rgb, frame.depth_m)
        if not request.candidate_labels:
            return detections
        requested = set(request.candidate_labels)
        return tuple(
            item
            for item in detections
            if item.label in requested or item.category in requested
        )


class YoloRecognitionBackend:
    name = "yolo_rgbd"

    def __init__(self, detector) -> None:
        if not callable(getattr(detector, "detect_one", None)):
            raise TypeError("YOLO detector needs a detect_one() method")
        self.detector = detector

    def detect(self, request: RecognitionRequest) -> Iterable[Detection]:
        frame = request.frame
        if frame.depth_m is None or frame.calibration is None:
            raise ValueError("YOLO RGB-D recognition requires depth and calibration")
        detections = self.detector.detect_one(
            frame.rgb,
            frame.depth_m,
            calibration=frame.calibration,
        )
        if not request.candidate_labels:
            return detections
        requested = set(request.candidate_labels)
        return tuple(
            item
            for item in detections
            if item.label in requested or item.category in requested
        )
