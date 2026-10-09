import math
from collections import deque
from typing import Mapping

import numpy as np

from vision.camera.isaac_camera_reader import CameraCalibration
from vision.state import Detection, SceneDetection


DEFAULT_LABEL_COLORS = {
    "cube_1": "blue",
    "cube_2": "red",
    "cube_3": "green",
    "red_cube": "red",
    "blue_cube": "blue",
    "green_cube": "green",
    "yellow_cube": "yellow",
    "tomato_soup_can": "red",
    "sugar_box": "yellow",
    "large_clamp": "dark",
}


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Reject isolated highlights while keeping the main object region."""

    mask = np.asarray(mask, dtype=bool)
    visited = np.zeros(mask.shape, dtype=bool)
    largest = []
    height, width = mask.shape

    for start_row, start_column in zip(*np.nonzero(mask), strict=True):
        if visited[start_row, start_column]:
            continue
        queue = deque([(int(start_row), int(start_column))])
        visited[start_row, start_column] = True
        component = []
        while queue:
            row, column = queue.popleft()
            component.append((row, column))
            for row_step, column_step in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                next_row = row + row_step
                next_column = column + column_step
                if (
                    0 <= next_row < height
                    and 0 <= next_column < width
                    and mask[next_row, next_column]
                    and not visited[next_row, next_column]
                ):
                    visited[next_row, next_column] = True
                    queue.append((next_row, next_column))
        if len(component) > len(largest):
            largest = component

    result = np.zeros(mask.shape, dtype=bool)
    if largest:
        rows, columns = zip(*largest, strict=True)
        result[rows, columns] = True
    return result


def _color_mask(rgb: np.ndarray, color_name: str) -> np.ndarray:
    image = np.asarray(rgb)[..., :3].astype(np.float32, copy=False)
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]

    if color_name == "red":
        return (
            (red >= 60.0)
            & (red > 1.20 * green)
            & (red > 1.20 * blue)
            & ((red - green) >= 20.0)
        )

    if color_name == "blue":
        return (
            (blue >= 45.0)
            & (blue > 1.15 * red)
            & (blue > 1.15 * green)
            & ((blue - red) >= 12.0)
        )

    if color_name == "green":
        return (
            (green >= 45.0)
            & (green > 1.15 * red)
            & (green > 1.15 * blue)
            & ((green - red) >= 12.0)
        )

    if color_name == "yellow":
        return (
            (red >= 80.0)
            & (green >= 70.0)
            & (blue <= 110.0)
            & (red > 1.25 * blue)
            & (green > 1.15 * blue)
        )

    if color_name == "dark":
        brightness = (red + green + blue) / 3.0
        spread = np.maximum.reduce((red, green, blue)) - np.minimum.reduce(
            (red, green, blue)
        )
        return (brightness <= 65.0) & (spread <= 35.0)

    raise ValueError(f"Unsupported color: {color_name!r}")


def _image_yaw(pixel_positions: np.ndarray) -> float:
    if len(pixel_positions) < 3:
        return 0.0

    centered = pixel_positions - pixel_positions.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    values, vectors = np.linalg.eigh(covariance)
    direction = vectors[:, int(np.argmax(values))]
    return float(math.atan2(direction[1], direction[0]))


class ColorDepthDetector:
    def __init__(
        self,
        min_pixels=12,
        confidence_floor=0.20,
        position_bias_m=(0.0, 0.0, 0.0),
        label_colors: Mapping[str, str] | None = None,
        label_position_bias_m: Mapping[str, tuple[float, float, float]] | None = None,
    ) -> None:
        if int(min_pixels) < 1:
            raise ValueError("min_pixels must be positive")
        if not 0.0 <= float(confidence_floor) <= 1.0:
            raise ValueError("confidence_floor must be between 0 and 1")
        position_bias = np.asarray(position_bias_m, dtype=np.float32).reshape(-1)
        if position_bias.shape != (3,) or not np.isfinite(position_bias).all():
            raise ValueError("position_bias_m must contain three finite values")
        self.min_pixels = int(min_pixels)
        self.confidence_floor = float(confidence_floor)
        self.position_bias_m = position_bias
        self.label_colors = {**DEFAULT_LABEL_COLORS, **dict(label_colors or {})}
        self.label_position_bias_m = {}
        for label, value in dict(label_position_bias_m or {}).items():
            bias = np.asarray(value, dtype=np.float32).reshape(-1)
            if bias.shape != (3,) or not np.isfinite(bias).all():
                raise ValueError(f"Position bias for {label!r} must be finite xyz")
            self.label_position_bias_m[str(label)] = bias

    def color_for_label(self, label: str) -> str:
        try:
            return self.label_colors[str(label)]
        except KeyError as error:
            choices = ", ".join(sorted(self.label_colors))
            raise ValueError(
                f"No color profile for {label!r}. Available labels: {choices}"
            ) from error

    def mask_for_label(self, rgb, label, color_name=None) -> np.ndarray:
        """Build the binary image mask used to locate one object label."""

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[-1] < 3:
            raise ValueError(f"rgb must have shape [H, W, 3+], got {image.shape}")
        color_name = color_name or self.color_for_label(str(label))
        mask = _color_mask(image, color_name)
        if str(label) == "tomato_soup_can":
            mask = _largest_connected_component(mask)
        return mask

    def detect_one(
        self,
        rgb,
        depth_m,
        calibration: CameraCalibration,
        label,
        color_name=None,
    ) -> Detection | None:
        image = np.asarray(rgb)
        depth = np.asarray(depth_m, dtype=np.float32)

        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]

        if image.ndim != 3 or image.shape[-1] < 3:
            raise ValueError(f"rgb must have shape [H, W, 3+], got {image.shape}")
        if depth.shape != image.shape[:2]:
            raise ValueError(
                f"depth shape {depth.shape} does not match RGB {image.shape[:2]}"
            )

        mask = self.mask_for_label(image, label, color_name)
        valid = mask & np.isfinite(depth) & (depth > 0.05)
        rows, columns = np.nonzero(valid)

        if len(columns) < self.min_pixels:
            return None

        pixels = np.stack((columns, rows), axis=1).astype(np.float64)
        center_pixel = np.median(pixels, axis=0)
        center_depth = float(np.median(depth[rows, columns]))
        position = calibration.deproject_pixel(center_pixel, center_depth)
        position = position + self.position_bias_m
        position = position + self.label_position_bias_m.get(
            str(label), np.zeros(3, dtype=np.float32)
        )

        image_area = float(mask.shape[0] * mask.shape[1])
        fill = min(len(columns) / max(image_area * 0.002, 1.0), 1.0)
        valid_ratio = min(len(columns) / max(float(mask.sum()), 1.0), 1.0)
        confidence = float(
            np.clip(0.15 + 0.55 * fill + 0.30 * valid_ratio, 0.0, 1.0)
        )

        if confidence < self.confidence_floor:
            return None

        return Detection(
            label=str(label),
            position_xyz_m=tuple(float(value) for value in position),
            yaw_rad=_image_yaw(pixels),
            confidence=confidence,
        )

    def detect_scene(
        self,
        rgb,
        depth_m,
        *,
        calibration: CameraCalibration,
        labels: tuple[str, ...],
    ) -> tuple[Detection, ...]:
        if not labels:
            raise ValueError("labels cannot be empty")
        if len(labels) != len(set(labels)):
            raise ValueError("labels cannot contain duplicates")
        detections = []
        for label in labels:
            detection = self.detect_one(
                rgb,
                depth_m,
                calibration,
                label,
                self.color_for_label(label),
            )
            if detection is not None:
                detection.validate()
                detections.append(detection)
        return tuple(detections)

    def detect_batch(
        self,
        rgb,
        depth_m,
        calibrations,
        object_label="cube_2",
        support_label="cube_1",
        object_color="red",
        support_color="blue",
    ) -> tuple[SceneDetection, ...]:
        rgb = np.asarray(rgb)
        depth_m = np.asarray(depth_m)
        if rgb.ndim != 4 or rgb.shape[-1] < 3:
            raise ValueError(f"rgb must have shape [N, H, W, 3+], got {rgb.shape}")
        if depth_m.shape[0] != rgb.shape[0]:
            raise ValueError("RGB and depth batch sizes differ")
        if len(calibrations) != rgb.shape[0]:
            raise ValueError("Calibration count must match RGB batch size")
        scenes = []

        for index, calibration in enumerate(calibrations):
            object_detection = self.detect_one(
                rgb[index],
                depth_m[index],
                calibration,
                object_label,
                object_color,
            )
            support_detection = self.detect_one(
                rgb[index],
                depth_m[index],
                calibration,
                support_label,
                support_color,
            )

            if object_detection is None:
                raise RuntimeError(
                    f"Object {object_label!r} was not detected in environment {index}"
                )

            if support_detection is None:
                raise RuntimeError(
                    f"Support {support_label!r} was not detected in environment {index}"
                )

            scene = SceneDetection(object_detection, support_detection)
            scene.validate()
            scenes.append(scene)

        return tuple(scenes)
