"""Optional YOLO instance-segmentation backend for metric RGB-D poses."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision.camera.isaac_camera_reader import CameraCalibration
from vision.detector.color_depth_detector import (
    ColorDepthDetector,
    _image_yaw,
    _largest_connected_component,
)
from vision.state import Detection


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Resizing YOLO masks requires opencv-python") from error
    return cv2.resize(
        mask.astype(np.float32),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )


class YoloRGBDDetector:
    """Convert YOLO masks and depth pixels into world-frame detections."""

    def __init__(
        self,
        checkpoint=None,
        *,
        model=None,
        device="0",
        confidence_floor=0.25,
        image_size=256,
        labels=("cube_2", "cube_1"),
        position_bias_m=(0.0, 0.0, 0.0),
    ) -> None:
        if not 0.0 <= float(confidence_floor) <= 1.0:
            raise ValueError("confidence_floor must be between 0 and 1")
        if int(image_size) < 32:
            raise ValueError("image_size must be at least 32")
        if not labels or len(labels) != len(set(labels)):
            raise ValueError("labels must be non-empty and distinct")
        bias = np.asarray(position_bias_m, dtype=np.float32).reshape(-1)
        if bias.shape != (3,) or not np.isfinite(bias).all():
            raise ValueError("position_bias_m must contain finite xyz values")

        if model is None:
            checkpoint_path = Path(checkpoint).expanduser().resolve()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError(
                    "YOLO vision requires the optional 'ultralytics' package"
                ) from error
            model = YOLO(str(checkpoint_path))
            self.checkpoint = checkpoint_path
        else:
            self.checkpoint = None

        self.model = model
        self.device = (
            str(device).split(":", 1)[1]
            if isinstance(device, str) and device.startswith("cuda:")
            else device
        )
        self.confidence_floor = float(confidence_floor)
        self.image_size = int(image_size)
        self.labels = tuple(str(label) for label in labels)
        self.position_bias_m = bias

    def _decode_result(
        self,
        result,
        depth_m,
        calibration: CameraCalibration,
    ) -> tuple[Detection, ...]:
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"depth must have shape [H, W] or [H, W, 1], got {depth.shape}")
        candidates = {label: [] for label in self.labels}
        if result.boxes is not None and result.masks is not None:
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            confidence = result.boxes.conf.detach().cpu().numpy()
            masks = result.masks.data.detach().cpu().numpy()
            for class_id, score, raw_mask in zip(
                classes, confidence, masks, strict=True
            ):
                names = result.names
                label = names.get(int(class_id)) if hasattr(names, "get") else names[int(class_id)]
                if label not in candidates or float(score) < self.confidence_floor:
                    continue
                resized = _resize_mask(raw_mask, depth.shape)
                component = _largest_connected_component(resized >= 0.5)
                candidates[label].append((float(score), component))

        detections = []
        for label in self.labels:
            options = sorted(candidates[label], key=lambda item: item[0], reverse=True)
            if not options:
                continue
            score, mask = options[0]
            valid = mask & np.isfinite(depth) & (depth > 0.05)
            rows, columns = np.nonzero(valid)
            if len(columns) < 12:
                continue
            pixels = np.stack((columns, rows), axis=1).astype(np.float64)
            center_pixel = np.median(pixels, axis=0)
            center_depth = float(np.median(depth[rows, columns]))
            position = (
                calibration.deproject_pixel(center_pixel, center_depth)
                + self.position_bias_m
            )
            detection = Detection(
                label=label,
                position_xyz_m=tuple(float(value) for value in position),
                yaw_rad=_image_yaw(pixels),
                confidence=score,
            )
            detection.validate()
            detections.append(detection)
        return tuple(detections)

    def detect_batch(self, images, depth_m, *, calibrations):
        rgb = np.asarray(images)
        depth = np.asarray(depth_m)
        if rgb.ndim != 4 or rgb.shape[-1] < 3:
            raise ValueError(f"images must have shape [N, H, W, 3+], got {rgb.shape}")
        if depth.shape[0] != rgb.shape[0]:
            raise ValueError("RGB and depth batch sizes differ")
        if isinstance(calibrations, CameraCalibration):
            calibrations = (calibrations,) * rgb.shape[0]
        if len(calibrations) != rgb.shape[0]:
            raise ValueError("Calibration count must match RGB batch size")

        sources = [np.ascontiguousarray(frame[..., :3][..., ::-1]) for frame in rgb]
        results = self.model.predict(
            source=sources,
            imgsz=self.image_size,
            conf=self.confidence_floor,
            device=self.device,
            batch=len(sources),
            retina_masks=True,
            verbose=False,
        )
        return tuple(
            self._decode_result(result, depth[index], calibrations[index])
            for index, result in enumerate(results)
        )

    def detect_one(self, rgb, depth_m, *, calibration: CameraCalibration):
        return self.detect_batch(
            np.asarray(rgb)[None],
            np.asarray(depth_m)[None],
            calibrations=(calibration,),
        )[0]

    def detect_one_hybrid(
        self,
        rgb,
        depth_m,
        *,
        calibration: CameraCalibration,
        fallback: ColorDepthDetector | None = None,
        disagreement_gate_m=0.05,
    ):
        if float(disagreement_gate_m) <= 0.0:
            raise ValueError("disagreement_gate_m must be positive")
        learned = self.detect_one(rgb, depth_m, calibration=calibration)
        learned_by_label = {item.label: item for item in learned}
        geometric = (fallback or ColorDepthDetector()).detect_scene(
            rgb,
            depth_m,
            calibration=calibration,
            labels=self.labels,
        )
        geometric_by_label = {item.label: item for item in geometric}
        complete = set(self.labels)
        use_fallback = set(learned_by_label) != complete
        if not use_fallback and set(geometric_by_label) == complete:
            use_fallback = any(
                np.linalg.norm(
                    np.asarray(learned_by_label[label].position_xyz_m[:2])
                    - np.asarray(geometric_by_label[label].position_xyz_m[:2])
                )
                > float(disagreement_gate_m)
                for label in self.labels
            )
        if use_fallback and set(geometric_by_label) == complete:
            return tuple(geometric_by_label[label] for label in self.labels), True
        return learned, False


YoloCubeRGBDDetector = YoloRGBDDetector
