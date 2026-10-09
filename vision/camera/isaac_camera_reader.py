from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch


DEFAULT_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "vision"
    / "rgbd_mapping.json"
)


def _to_tensor(value) -> torch.Tensor:
    if hasattr(value, "torch"):
        value = value.torch

    return torch.as_tensor(value)


def _quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    quaternion = quaternion / np.linalg.norm(quaternion)
    x, y, z, w = quaternion

    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


@dataclass(frozen=True)
class CameraCalibration:
    intrinsic: np.ndarray
    camera_to_world: np.ndarray

    def validate(self) -> None:
        intrinsic = np.asarray(self.intrinsic, dtype=np.float64)
        transform = np.asarray(self.camera_to_world, dtype=np.float64)
        if intrinsic.shape != (3, 3):
            raise ValueError(f"intrinsic must have shape [3, 3], got {intrinsic.shape}")
        if transform.shape != (4, 4):
            raise ValueError(
                f"camera_to_world must have shape [4, 4], got {transform.shape}"
            )
        if not np.isfinite(intrinsic).all() or not np.isfinite(transform).all():
            raise ValueError("Camera calibration contains NaN or Inf")
        if intrinsic[0, 0] <= 0.0 or intrinsic[1, 1] <= 0.0:
            raise ValueError("Camera focal lengths must be positive")

    def deproject_pixel(self, pixel_uv, depth_m) -> np.ndarray:
        self.validate()
        intrinsic = np.asarray(self.intrinsic, dtype=np.float64)
        transform = np.asarray(self.camera_to_world, dtype=np.float64)
        pixel = np.asarray(pixel_uv, dtype=np.float64)
        depth = float(depth_m)
        if pixel.shape != (2,) or not np.isfinite(pixel).all():
            raise ValueError("pixel_uv must contain two finite values")
        if not np.isfinite(depth) or depth <= 0.0:
            raise ValueError("depth_m must be finite and positive")

        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]
        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]

        camera_point = np.array(
            (
                (pixel[0] - cx) * depth / fx,
                (pixel[1] - cy) * depth / fy,
                depth,
                1.0,
            ),
            dtype=np.float64,
        )
        world_point = transform @ camera_point
        if abs(float(world_point[3])) > 1.0e-9:
            world_point = world_point / world_point[3]
        return world_point[:3].astype(np.float32)

    def deproject_pixels(self, pixels_uv, depth_m) -> np.ndarray:
        """Vectorized pixel-to-world projection for masks and point clouds."""

        self.validate()
        pixels = np.asarray(pixels_uv, dtype=np.float64)
        depths = np.asarray(depth_m, dtype=np.float64)
        if pixels.ndim < 1 or pixels.shape[-1] != 2:
            raise ValueError("pixels_uv must have shape [..., 2]")
        if depths.shape != pixels.shape[:-1]:
            raise ValueError("depth_m shape must match pixels_uv without its last axis")
        if (
            not np.isfinite(pixels).all()
            or not np.isfinite(depths).all()
            or np.any(depths <= 0.0)
        ):
            raise ValueError("Pixels and depths must be finite; depths must be positive")

        intrinsic = np.asarray(self.intrinsic, dtype=np.float64)
        camera_points = np.empty((*depths.shape, 4), dtype=np.float64)
        camera_points[..., 0] = (
            (pixels[..., 0] - intrinsic[0, 2]) * depths / intrinsic[0, 0]
        )
        camera_points[..., 1] = (
            (pixels[..., 1] - intrinsic[1, 2]) * depths / intrinsic[1, 1]
        )
        camera_points[..., 2] = depths
        camera_points[..., 3] = 1.0
        world_points = camera_points @ np.asarray(
            self.camera_to_world, dtype=np.float64
        ).T
        homogeneous = world_points[..., 3:4]
        world_points = np.divide(
            world_points,
            homogeneous,
            out=world_points,
            where=np.abs(homogeneous) > 1.0e-9,
        )
        return world_points[..., :3].astype(np.float32)


@dataclass(frozen=True)
class RGBDFrameBatch:
    rgb: np.ndarray
    depth_m: np.ndarray
    calibrations: tuple[CameraCalibration, ...]


def install_rgbd_camera(
    environment_config,
    camera_name="v4_dataset_camera",
    width=84,
    height=84,
    update_period_s=0.05,
) -> None:
    if int(width) < 1 or int(height) < 1:
        raise ValueError("Camera width and height must be positive")
    if float(update_period_s) <= 0.0:
        raise ValueError("Camera update period must be positive")
    import isaaclab.sim as simulation_utils
    from isaaclab.sensors import CameraCfg

    camera_config = CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{camera_name}",
        update_period=float(update_period_s),
        height=int(height),
        width=int(width),
        data_types=["rgb", "distance_to_image_plane"],
        spawn=simulation_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 0.33),
            # This is the ROS/xyzw pose used by IsaacLab's Franka stack task.
            rot=(0.5963, 0.5963, -0.3799, -0.3799),
            convention="ros",
        ),
    )
    setattr(environment_config.scene, camera_name, camera_config)


class IsaacCameraReader:
    def __init__(
        self,
        environment,
        camera_name="v4_dataset_camera",
        calibration_path=None,
    ) -> None:
        self.base_environment = getattr(environment, "unwrapped", environment)
        self.camera_name = camera_name
        self.calibration_path = (
            None
            if calibration_path is None
            else Path(calibration_path).resolve()
        )
        self.saved_calibration = self._load_saved_calibration()

    def _load_saved_calibration(self):
        if self.calibration_path is None:
            return None
        payload = json.loads(
            self.calibration_path.read_text(encoding="utf-8")
        )
        if payload.get("schema") != "stage_vla.vision_calibration.v1":
            raise ValueError("Unsupported vision calibration schema")
        intrinsic = np.asarray(payload["intrinsic"], dtype=np.float64)
        camera_to_root = np.asarray(
            payload["camera_to_root"],
            dtype=np.float64,
        )
        calibration = CameraCalibration(intrinsic, camera_to_root)
        calibration.validate()
        return calibration

    def read(self) -> RGBDFrameBatch:
        if self.camera_name not in self.base_environment.scene.keys():
            raise KeyError(
                f"Camera {self.camera_name!r} is not installed in the environment"
            )
        camera = self.base_environment.scene[self.camera_name]
        output = camera.data.output

        rgb = _to_tensor(output["rgb"])
        depth = _to_tensor(output["distance_to_image_plane"])

        if torch.is_floating_point(rgb):
            if rgb.numel() and float(rgb.max().item()) <= 1.0 + 1.0e-6:
                rgb = rgb * 255.0
            rgb = rgb.round().clamp(0.0, 255.0).to(torch.uint8)
        else:
            rgb = rgb.to(torch.uint8)

        rgb = rgb[..., :3]

        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]

        intrinsic = _to_tensor(camera.data.intrinsic_matrices)
        position = _to_tensor(camera.data.pos_w)
        quaternion = _to_tensor(camera.data.quat_w_ros)
        environment_origins = _to_tensor(self.base_environment.scene.env_origins)

        intrinsic = intrinsic.detach().cpu().numpy()
        position = position.detach().cpu().numpy()
        quaternion = quaternion.detach().cpu().numpy()
        environment_origins = environment_origins.detach().cpu().numpy()

        if self.saved_calibration is not None and not np.allclose(
            self.saved_calibration.intrinsic,
            intrinsic[0],
            atol=1.0e-3,
            rtol=1.0e-4,
        ):
            raise RuntimeError(
                "Saved RGB-D calibration intrinsic does not match the "
                "runtime camera resolution."
            )

        calibrations = []

        for index in range(rgb.shape[0]):
            if self.saved_calibration is None:
                camera_to_world = np.eye(4, dtype=np.float64)
                camera_to_world[:3, :3] = _quaternion_xyzw_to_matrix(
                    quaternion[index]
                )
                camera_to_world[:3, 3] = position[index]
            else:
                camera_to_world = np.array(
                    self.saved_calibration.camera_to_world,
                    dtype=np.float64,
                    copy=True,
                )
                camera_to_world[:3, 3] += environment_origins[index, :3]
            calibrations.append(
                CameraCalibration(
                    intrinsic=intrinsic[index],
                    camera_to_world=camera_to_world,
                )
            )

        return RGBDFrameBatch(
            rgb=np.ascontiguousarray(rgb.detach().cpu().numpy()),
            depth_m=np.ascontiguousarray(
                depth.detach().cpu().numpy().astype(np.float32, copy=False)
            ),
            calibrations=tuple(calibrations),
        )
