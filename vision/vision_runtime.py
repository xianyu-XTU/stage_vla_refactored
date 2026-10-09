import numpy as np
import torch

from action import ActionInterface
from vision.camera.isaac_camera_reader import IsaacCameraReader
from vision.detector.color_depth_detector import ColorDepthDetector
from vision.recognition import (
    ColorDepthRecognitionBackend,
    ObjectRecognitionModule,
    VisionFrame,
)
from vision.service import VisionService
from vision.state import Detection, VisionStateAdapter


DEFAULT_CUBE_POSITION_BIASES_M = {
    # Current IsaacLab camera calibration for the verified two-cube scene.
    "cube_2": (-0.00792, 0.00443, -0.01142),
    "cube_1": (-0.01425, 0.00569, -0.00422),
}


def create_default_color_depth_detector():
    """Create the compact RGB-D backend used by the legacy cube task."""

    return ColorDepthDetector(
        min_pixels=16,
        confidence_floor=0.50,
        label_position_bias_m=DEFAULT_CUBE_POSITION_BIASES_M,
    )


class VisionRuntime:
    def __init__(
        self,
        environment,
        action_interface: ActionInterface | None = None,
        camera_name="v4_dataset_camera",
        object_label="cube_2",
        support_label="cube_1",
        object_color="red",
        support_color="blue",
        detector=None,
        vision_service: VisionService | None = None,
        calibration_path=None,
        max_stale_frames=2,
        max_support_stale_frames=4096,
    ) -> None:
        self.environment = environment
        self.action_interface = action_interface
        self.camera_reader = IsaacCameraReader(
            environment,
            camera_name,
            calibration_path=calibration_path,
        )
        self.detector = detector or create_default_color_depth_detector()
        self.object_label = object_label
        self.support_label = support_label
        self.object_color = object_color
        self.support_color = support_color
        self.max_stale_frames = int(max_stale_frames)
        self.max_support_stale_frames = int(max_support_stale_frames)
        if self.max_stale_frames < 0 or self.max_support_stale_frames < 0:
            raise ValueError("Vision stale-frame limits must be non-negative")
        self._tracked = []
        self._stale_age = []
        self._object_anchor = None
        self._end_effector_anchor = None
        self.vision_service = vision_service or VisionService(
            ObjectRecognitionModule(
                ColorDepthRecognitionBackend(
                    self.detector,
                    default_labels=(self.object_label, self.support_label),
                )
            )
        )

    def reset(self) -> None:
        """Clear temporal tracking after the simulator is reset."""

        self._tracked = []
        self._stale_age = []
        self._object_anchor = None
        self._end_effector_anchor = None

    @staticmethod
    def _as_numpy(value, *, dtype=None):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    def _ensure_tracking(self, count) -> None:
        if len(self._tracked) == count:
            return
        self._tracked = [dict() for _ in range(count)]
        self._stale_age = [dict() for _ in range(count)]
        self._object_anchor = np.full((count, 3), np.nan, dtype=np.float32)
        self._end_effector_anchor = np.full(
            (count, 3), np.nan, dtype=np.float32
        )

    def _motion_state(self, count):
        if self.action_interface is None:
            return None, np.zeros(count, dtype=bool)
        state = self.action_interface.runtime.state_reader.read_state()
        end_effector = self._as_numpy(
            state["end_effector"], dtype=np.float32
        )[:, :3]
        held = self._as_numpy(state["physical_grasp"], dtype=bool).reshape(-1)
        if end_effector.shape != (count, 3) or held.shape != (count,):
            raise ValueError("Motion state does not match the camera batch")
        return end_effector, held

    def _resolve_detections(
        self, index, detections, end_effector, held
    ) -> tuple[tuple[Detection, ...], tuple[str, ...]]:
        current = {item.label: item for item in detections}
        resolved = []
        fallback_labels = []
        for label in (self.object_label, self.support_label):
            detection = current.get(label)
            if detection is not None:
                self._tracked[index][label] = detection
                self._stale_age[index][label] = 0
                if label == self.object_label and end_effector is not None:
                    self._object_anchor[index] = detection.position_xyz_m
                    self._end_effector_anchor[index] = end_effector[index]
                resolved.append(detection)
                continue

            previous = self._tracked[index].get(label)
            age = self._stale_age[index].get(label, 0) + 1
            limit = (
                self.max_support_stale_frames
                if label == self.support_label
                else self.max_stale_frames
            )

            if (
                label == self.object_label
                and held[index]
                and end_effector is not None
                and np.isfinite(self._object_anchor[index]).all()
                and np.isfinite(self._end_effector_anchor[index]).all()
            ):
                position = (
                    self._object_anchor[index]
                    + end_effector[index]
                    - self._end_effector_anchor[index]
                )
                previous = Detection(
                    label=label,
                    position_xyz_m=tuple(float(value) for value in position),
                    yaw_rad=0.0 if previous is None else previous.yaw_rad,
                    confidence=0.0 if previous is None else previous.confidence,
                )
                self._tracked[index][label] = previous
                self._stale_age[index][label] = age
                resolved.append(previous)
                fallback_labels.append(label)
                continue

            if previous is not None and age <= limit:
                self._stale_age[index][label] = age
                resolved.append(previous)
                fallback_labels.append(label)
                continue

            self._stale_age[index][label] = age

        return tuple(resolved), tuple(fallback_labels)

    @property
    def device(self):
        if self.action_interface is not None:
            return self.action_interface.runtime.device

        base_environment = getattr(self.environment, "unwrapped", self.environment)
        return torch.device(getattr(base_environment, "device", "cpu"))

    def detect(self) -> dict:
        frames = self.camera_reader.read()
        self._ensure_tracking(len(frames.calibrations))
        end_effector, held = self._motion_state(len(frames.calibrations))
        scenes = []
        recognition_results = []
        fallback_by_environment = []
        adapter = VisionStateAdapter(self.object_label, self.support_label)
        for index, calibration in enumerate(frames.calibrations):
            result = self.vision_service.observe(
                VisionFrame(
                    rgb=frames.rgb[index],
                    depth_m=frames.depth_m[index],
                    calibration=calibration,
                    frame_id=f"{self.camera_reader.camera_name}:{index}",
                ),
                candidate_labels=(self.object_label, self.support_label),
                require_all=False,
            )
            recognition_results.append(result)
            resolved, fallback_labels = self._resolve_detections(
                index, result.detections, end_effector, held
            )
            scenes.append(adapter.from_detections(resolved))
            fallback_by_environment.append(fallback_labels)
        scenes = tuple(scenes)

        object_position = torch.tensor(
            [scene.object_detection.position_xyz_m for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )
        support_position = torch.tensor(
            [scene.support_detection.position_xyz_m for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )

        return {
            "scenes": scenes,
            "recognition": tuple(recognition_results),
            "fallback_labels": tuple(fallback_by_environment),
            "object_position": object_position,
            "support_position": support_position,
        }

    def build_action_request(self, action_name) -> tuple[dict, dict]:
        vision_result = self.detect()
        request = {
            "action": action_name,
            "object": self.object_label,
            "target": self.support_label,
            "object_position": vision_result["object_position"],
            "support_position": vision_result["support_position"],
        }
        return request, vision_result

    def test(self, action_name) -> dict:
        if self.action_interface is None:
            raise RuntimeError("VisionRuntime needs an ActionInterface")

        request, vision_result = self.build_action_request(action_name)
        result = self.action_interface.test(request)
        result["vision"] = vision_result
        return result

    def execute(self, action_name) -> dict:
        if self.action_interface is None:
            raise RuntimeError("VisionRuntime needs an ActionInterface")

        request, vision_result = self.build_action_request(action_name)
        result = self.action_interface.execute(request)
        result["vision"] = vision_result
        return result
