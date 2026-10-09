import numpy as np


class FFmpegWriter:
    def __init__(
        self,
        path,
        width,
        height,
        fps,
        codec,
        quality,
    ) -> None:
        import imageio_ffmpeg

        self.generator = imageio_ffmpeg.write_frames(
            str(path),
            size=(int(width), int(height)),
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=float(fps),
            codec=str(codec),
            quality=int(quality),
            macro_block_size=1,
            ffmpeg_log_level="warning",
        )
        self.generator.send(None)
        self.closed = False

    def append_data(self, frame) -> None:
        if self.closed:
            raise RuntimeError("FFmpeg writer is already closed")

        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self.generator.send(frame)

    def close(self) -> None:
        if not self.closed:
            self.generator.close()
            self.closed = True
