"""Deployment helpers for the frozen V5 cube-segmentation checkpoint."""

from __future__ import annotations

from pathlib import Path

from vision.detector.yolo_rgbd_detector import YoloRGBDDetector
from vision.recognition import ObjectRecognitionModule, YoloRecognitionBackend
from vision.service import VisionService
from vision.vision_runtime import DEFAULT_CUBE_POSITION_BIASES_M


DEFAULT_YOLO_CUBE_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "weight"
    / "yolo26n_cube_seg_pilot_v2_best.pt"
)

V5_CUBE_CLASS_NAME_MAP = {
    "red_cube": "cube_2",
    "blue_cube": "cube_1",
}

SHAPE_OBJECT_CLASSES = (
    "cube",
    "cracker_box",
    "sugar_box",
    "tomato_soup_can",
    "mustard_bottle",
    "banana",
    "large_clamp",
    "carrot",
    "basket",
)


def create_yolo_cube_detector(
    checkpoint=DEFAULT_YOLO_CUBE_CHECKPOINT,
    *,
    device="cuda:0",
    confidence_floor=0.25,
    image_size=256,
    model=None,
) -> YoloRGBDDetector:
    """Load the frozen two-cube YOLO model without starting training."""

    return YoloRGBDDetector(
        checkpoint=checkpoint,
        model=model,
        device=device,
        confidence_floor=confidence_floor,
        image_size=image_size,
        labels=tuple(V5_CUBE_CLASS_NAME_MAP.values()),
        class_name_map=V5_CUBE_CLASS_NAME_MAP,
        label_position_bias_m=DEFAULT_CUBE_POSITION_BIASES_M,
    )


def create_contour_yolo_detector(
    checkpoint,
    *,
    labels,
    class_name_map=None,
    device="cuda:0",
    confidence_floor=0.25,
    image_size=256,
    model=None,
) -> YoloRGBDDetector:
    """Load a checkpoint trained only on depth-contour input images."""

    return create_semantic_yolo_detector(
        checkpoint,
        labels=labels,
        class_name_map=class_name_map,
        input_mode="depth_contour",
        device=device,
        confidence_floor=confidence_floor,
        image_size=image_size,
        model=model,
    )


def create_semantic_yolo_detector(
    checkpoint,
    *,
    labels,
    class_name_map=None,
    input_mode="rgb",
    device="cuda:0",
    confidence_floor=0.25,
    image_size=256,
    model=None,
) -> YoloRGBDDetector:
    """Load an instance model whose output classes describe object identity."""

    labels = tuple(str(label) for label in labels)
    return YoloRGBDDetector(
        checkpoint=checkpoint,
        model=model,
        device=device,
        confidence_floor=confidence_floor,
        image_size=image_size,
        labels=labels,
        class_name_map=class_name_map,
        input_mode=input_mode,
        preserve_instances=True,
    )


def create_yolo_cube_vision_service(
    checkpoint=DEFAULT_YOLO_CUBE_CHECKPOINT,
    *,
    device="cuda:0",
    confidence_floor=0.25,
    image_size=256,
) -> VisionService:
    """Create the application-facing service for the deployed YOLO model."""

    detector = create_yolo_cube_detector(
        checkpoint,
        device=device,
        confidence_floor=confidence_floor,
        image_size=image_size,
    )
    recognizer = ObjectRecognitionModule(
        YoloRecognitionBackend(detector),
        confidence_floor=confidence_floor,
        known_labels=tuple(V5_CUBE_CLASS_NAME_MAP.values()),
    )
    return VisionService(recognizer)


__all__ = [
    "DEFAULT_YOLO_CUBE_CHECKPOINT",
    "SHAPE_OBJECT_CLASSES",
    "V5_CUBE_CLASS_NAME_MAP",
    "create_yolo_cube_detector",
    "create_contour_yolo_detector",
    "create_semantic_yolo_detector",
    "create_yolo_cube_vision_service",
]
