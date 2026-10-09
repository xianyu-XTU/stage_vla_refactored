from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameCapture:
    width: int
    height: int

    def __post_init__(self) -> None:
        if int(self.width) < 1 or int(self.height) < 1:
            raise ValueError("Capture width and height must be positive")

    def capture(self, payload) -> np.ndarray:
        value = payload

        if callable(getattr(value, "detach", None)):
            value = value.detach()

        if callable(getattr(value, "cpu", None)):
            value = value.cpu()

        if callable(getattr(value, "numpy", None)):
            value = value.numpy()

        frame = np.asarray(value)

        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("RGB frame must have shape [height, width, channels]")

        frame = frame[..., :3]

        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                "RGB frame resolution does not match the video configuration"
            )

        if np.issubdtype(frame.dtype, np.floating):
            maximum = float(np.nanmax(frame)) if frame.size else 0.0

            if maximum <= 1.0 + 1.0e-6:
                frame = frame * 255.0

            frame = np.rint(frame)

        if not np.isfinite(frame).all():
            raise ValueError("RGB frame contains NaN or Inf")

        frame = np.clip(frame, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(frame)
