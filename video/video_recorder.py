import warnings

import numpy as np

from video.config import RecordingConfig, RecordingResult
from video.ffmpeg_writer import FFmpegWriter
from video.overlay import draw_overlay


class VideoRecorder:
    def __init__(self, config: RecordingConfig, writer_factory=None) -> None:
        self.config = config
        self.writer_factory = writer_factory
        self.writer = None
        self.started = False
        self.stopped = False
        self.frame_count = 0
        self.error = None

    @property
    def active(self) -> bool:
        return self.started and not self.stopped and self.writer is not None

    def _handle_error(self, error: Exception) -> None:
        self.error = f"{type(error).__name__}: {error}"
        writer = self.writer
        self.writer = None

        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass

        if self.config.strict:
            raise error

        warnings.warn(
            f"Video recording disabled: {self.error}",
            RuntimeWarning,
        )

    def fail(self, error: Exception) -> None:
        if not self.started or self.stopped:
            raise RuntimeError("Video recording is not active")

        self._handle_error(error)

    def start(self) -> None:
        if self.started:
            raise RuntimeError("VideoRecorder.start() can only be called once")

        self.started = True

        try:
            self.config.path.parent.mkdir(parents=True, exist_ok=True)
            writer_factory = self.writer_factory

            if writer_factory is None:
                try:
                    import imageio.v2 as imageio
                except ModuleNotFoundError:
                    self.writer = FFmpegWriter(
                        path=self.config.path,
                        width=self.config.width,
                        height=self.config.height,
                        fps=self.config.fps,
                        codec=self.config.codec,
                        quality=self.config.quality,
                    )
                else:
                    self.writer = imageio.get_writer(
                        self.config.path,
                        fps=self.config.fps,
                        codec=self.config.codec,
                        quality=self.config.quality,
                        macro_block_size=None,
                    )
            else:
                self.writer = writer_factory(
                    self.config.path,
                    fps=self.config.fps,
                    codec=self.config.codec,
                    quality=self.config.quality,
                    macro_block_size=None,
                )
        except Exception as error:
            self._handle_error(error)

    def capture(
        self,
        frame: np.ndarray,
        step: int,
        action_name: str,
        environment_index: int = 0,
        status: str | None = None,
    ) -> None:
        if not self.started or self.stopped:
            raise RuntimeError("Video recording is not active")

        if self.writer is None:
            return

        try:
            expected_shape = (
                self.config.height,
                self.config.width,
                3,
            )

            if np.asarray(frame).shape != expected_shape:
                raise ValueError(
                    f"Video frame must have shape {expected_shape}"
                )

            rendered_frame = draw_overlay(
                frame,
                step=step,
                action_name=action_name,
                environment_index=environment_index,
                status=status,
            )
            self.writer.append_data(rendered_frame)
            self.frame_count += 1
        except Exception as error:
            self._handle_error(error)

    def stop(self) -> RecordingResult:
        if not self.started:
            raise RuntimeError("VideoRecorder.stop() called before start()")

        if self.stopped:
            raise RuntimeError("VideoRecorder.stop() can only be called once")

        self.stopped = True

        if self.writer is not None:
            writer = self.writer
            self.writer = None

            try:
                writer.close()
            except Exception as error:
                self._handle_error(error)

        completed = (
            self.error is None
            and self.frame_count > 0
            and self.config.path.is_file()
        )

        if self.config.strict and self.frame_count == 0:
            raise RuntimeError("Video recording captured no frames")

        if self.config.strict and not self.config.path.is_file():
            raise RuntimeError(
                f"Video output was not created: {self.config.path}"
            )

        return RecordingResult(
            path=self.config.path,
            frames=self.frame_count,
            fps=float(self.config.fps),
            width=int(self.config.width),
            height=int(self.config.height),
            duration_s=self.frame_count / float(self.config.fps),
            completed=completed,
            error=self.error,
        )
