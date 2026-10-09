from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class RecordingConfig:
    path: Path
    width: int = 640
    height: int = 480
    fps: float = 20.0
    strict: bool = True
    codec: str = "libx264"
    quality: int = 8

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

        if int(self.width) < 1 or int(self.height) < 1:
            raise ValueError("Video width and height must be positive")

        if not math.isfinite(float(self.fps)) or self.fps <= 0.0:
            raise ValueError("Video fps must be finite and positive")

        if not self.codec.strip():
            raise ValueError("Video codec cannot be empty")

        if not 0 <= int(self.quality) <= 10:
            raise ValueError("Video quality must be between 0 and 10")


@dataclass(frozen=True)
class RecordingResult:
    path: Path
    frames: int
    fps: float
    width: int
    height: int
    duration_s: float
    completed: bool
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "path": str(self.path),
            "frames": self.frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "duration_s": self.duration_s,
            "completed": self.completed,
            "error": self.error,
        }
