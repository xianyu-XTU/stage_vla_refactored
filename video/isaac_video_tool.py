from collections.abc import Mapping
from pathlib import Path

from video.config import RecordingConfig
from video.frame_capture import FrameCapture
from video.video_recorder import VideoRecorder


OBSERVER_CAMERA_NAME = "observer_camera"


def install_observer_camera(
    environment_config,
    camera_name=OBSERVER_CAMERA_NAME,
    width=640,
    height=480,
    fps=20.0,
) -> None:
    if int(width) < 1 or int(height) < 1:
        raise ValueError("Observer camera width and height must be positive")

    if float(fps) <= 0.0:
        raise ValueError("Observer camera fps must be positive")

    if hasattr(environment_config.scene, camera_name):
        raise ValueError(f"Scene already contains {camera_name!r}")

    import isaaclab.sim as simulation_utils
    from isaaclab.sensors import CameraCfg

    camera_config = CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{camera_name}",
        update_period=1.0 / float(fps),
        height=int(height),
        width=int(width),
        data_types=["rgb"],
        spawn=simulation_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 4.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 0.40),
            rot=(-0.61237, -0.61237, 0.35355, 0.35355),
            convention="ros",
        ),
    )
    setattr(environment_config.scene, camera_name, camera_config)


class IsaacVideoTool:
    def __init__(
        self,
        environment,
        output_path,
        camera_name=OBSERVER_CAMERA_NAME,
        width=640,
        height=480,
        fps=20.0,
        environment_index=0,
        strict=True,
    ) -> None:
        self.base_environment = getattr(environment, "unwrapped", environment)
        self.camera_name = camera_name
        self.environment_index = int(environment_index)
        self.frame_capture = FrameCapture(int(width), int(height))
        self.recorder = VideoRecorder(
            RecordingConfig(
                path=Path(output_path),
                width=int(width),
                height=int(height),
                fps=float(fps),
                strict=bool(strict),
            )
        )

    def _read_rgb(self):
        camera = self.base_environment.scene[self.camera_name]
        output = camera.data.output

        if not isinstance(output, Mapping) or "rgb" not in output:
            raise ValueError(
                f"Camera {self.camera_name!r} does not provide RGB output"
            )

        rgb_batch = output["rgb"]

        if self.environment_index < 0:
            raise IndexError("environment_index cannot be negative")

        try:
            return rgb_batch[self.environment_index, ..., :3]
        except IndexError as error:
            raise IndexError(
                f"Environment {self.environment_index} is not available "
                f"in camera {self.camera_name!r}"
            ) from error

    def start(self) -> None:
        self.recorder.start()

    def set_view(self, eye, target) -> None:
        """Position the observer camera using a world-space look-at target."""

        camera = self.base_environment.scene[self.camera_name]
        camera.set_world_poses_from_view(
            eyes=[tuple(float(value) for value in eye)],
            targets=[tuple(float(value) for value in target)],
            env_ids=[self.environment_index],
        )
        self.base_environment.sim.forward()
        self.base_environment.scene.update(dt=self.base_environment.physics_dt)

    def capture(
        self,
        action_name,
        step,
        status=None,
    ) -> None:
        if not self.recorder.active:
            return

        try:
            frame = self.frame_capture.capture(self._read_rgb())
            self.recorder.capture(
                frame=frame,
                step=int(step),
                action_name=str(action_name),
                environment_index=self.environment_index,
                status=status,
            )
        except Exception as error:
            self.recorder.fail(error)

    def capture_task_step(self, task_result: Mapping) -> None:
        self.capture(
            action_name=task_result.get("executed_action", "UNKNOWN"),
            step=task_result.get("total_steps", 0),
            status=task_result.get("status"),
        )

    def stop(self):
        return self.recorder.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exception_type, exception, traceback):
        if self.recorder.started and not self.recorder.stopped:
            self.stop()

        return False
