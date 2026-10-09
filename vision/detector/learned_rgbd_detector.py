import json
from pathlib import Path

import numpy as np
import torch

from vision.camera.isaac_camera_reader import CameraCalibration
from vision.detector.color_depth_detector import ColorDepthDetector
from vision.network.compact_rgbd_network import (
    CompactRGBDNetwork,
    decode_output,
    pack_rgbd,
)
from vision.state import Detection, SceneDetection


class LearnedRGBDDetector:
    def __init__(
        self,
        weight_path,
        normalization_path,
        device=None,
        confidence_floor=0.50,
        labels=("cube_2", "cube_1"),
    ) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        if not 0.0 <= float(confidence_floor) <= 1.0:
            raise ValueError("confidence_floor must be between 0 and 1")
        if len(labels) != 2 or len(set(labels)) != 2:
            raise ValueError("The compact RGB-D model requires two distinct labels")

        weight_path = Path(weight_path).expanduser().resolve()
        normalization_path = Path(normalization_path).expanduser().resolve()
        if not weight_path.is_file():
            raise FileNotFoundError(weight_path)
        if not normalization_path.is_file():
            raise FileNotFoundError(normalization_path)

        self.device = torch.device(device)
        self.confidence_floor = float(confidence_floor)
        self.labels = tuple(str(label) for label in labels)
        try:
            self.network = torch.jit.load(
                str(weight_path), map_location=self.device
            ).eval()
        except (RuntimeError, ValueError):
            self.network = CompactRGBDNetwork().to(self.device)
            weights = torch.load(
                weight_path,
                map_location=self.device,
                weights_only=True,
            )
            self.network.load_state_dict(weights, strict=True)
        self.network.eval()

        normalization = json.loads(
            normalization_path.read_text(encoding="utf-8")
        )
        self.position_mean = torch.as_tensor(
            normalization["position_mean"],
            dtype=torch.float32,
            device=self.device,
        )
        self.position_std = torch.as_tensor(
            normalization["position_std"],
            dtype=torch.float32,
            device=self.device,
        )
        if self.position_mean.shape != (3,) or self.position_std.shape != (3,):
            raise ValueError("Normalization must contain three means and stds")
        if (
            not torch.isfinite(self.position_mean).all()
            or not torch.isfinite(self.position_std).all()
            or torch.any(self.position_std <= 0.0)
        ):
            raise ValueError("Normalization values must be finite with positive std")

    def predict(self, rgb, depth_m) -> tuple[torch.Tensor, torch.Tensor]:
        rgbd = pack_rgbd(rgb, depth_m, device=self.device)

        with torch.inference_mode():
            output = self.network(rgbd)
            normalized_positions, confidence = decode_output(output)
            positions = (
                normalized_positions * self.position_std
                + self.position_mean
            )

        return positions, confidence

    def detect_one(self, rgb, depth_m) -> tuple[Detection, ...]:
        image = np.asarray(rgb)
        depth = np.asarray(depth_m)
        if image.ndim != 3:
            raise ValueError(f"rgb must be one HWC frame, got {image.shape}")
        if depth.ndim not in (2, 3):
            raise ValueError(f"depth must be one HW or HW1 frame, got {depth.shape}")

        positions, confidence = self.predict(image[None], depth[None])
        positions = positions.detach().cpu()
        confidence = confidence.detach().cpu()
        detections = []
        for index, label in enumerate(self.labels):
            score = float(confidence[0, index])
            if score < self.confidence_floor:
                continue
            detection = Detection(
                label=label,
                position_xyz_m=tuple(
                    float(value) for value in positions[0, index]
                ),
                yaw_rad=0.0,
                confidence=score,
            )
            detection.validate()
            detections.append(detection)
        return tuple(detections)

    def detect_one_hybrid(
        self,
        rgb,
        depth_m,
        *,
        calibration: CameraCalibration,
        fallback: ColorDepthDetector | None = None,
        disagreement_gate_m=0.05,
    ) -> tuple[tuple[Detection, ...], bool]:
        if float(disagreement_gate_m) <= 0.0:
            raise ValueError("disagreement_gate_m must be positive")

        learned = self.detect_one(rgb, depth_m)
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

    def detect_batch(
        self,
        rgb,
        depth_m,
        calibrations=None,
        object_label=None,
        support_label=None,
        object_color=None,
        support_color=None,
    ) -> tuple[SceneDetection, ...]:
        del calibrations, object_color, support_color
        object_label = object_label or self.labels[0]
        support_label = support_label or self.labels[1]
        positions, confidence = self.predict(rgb, depth_m)
        positions = positions.detach().cpu()
        confidence = confidence.detach().cpu()
        scenes = []

        for index in range(len(positions)):
            object_confidence = float(confidence[index, 0])
            support_confidence = float(confidence[index, 1])

            if object_confidence < self.confidence_floor:
                raise RuntimeError(
                    f"Object confidence is too low in environment {index}"
                )

            if support_confidence < self.confidence_floor:
                raise RuntimeError(
                    f"Support confidence is too low in environment {index}"
                )

            scene = SceneDetection(
                object_detection=Detection(
                    label=object_label,
                    position_xyz_m=tuple(
                        float(value) for value in positions[index, 0]
                    ),
                    yaw_rad=0.0,
                    confidence=object_confidence,
                ),
                support_detection=Detection(
                    label=support_label,
                    position_xyz_m=tuple(
                        float(value) for value in positions[index, 1]
                    ),
                    yaw_rad=0.0,
                    confidence=support_confidence,
                ),
            )
            scene.validate()
            scenes.append(scene)

        return tuple(scenes)
