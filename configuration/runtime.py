from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    command: str = "把红色方块放到蓝色方块上"
    robot: str = "franka"
    seed: int = 61081
    use_vision: bool = False
    record_video: bool = True
    output_dir: Path = Path("output")
    video_width: int = 640
    video_height: int = 480
    video_fps: float = 20.0

    @classmethod
    def load(cls, path) -> "RuntimeConfig":
        config_path = Path(path).resolve()
        payload = json.loads(config_path.read_text(encoding="utf-8"))

        if payload.get("schema") != "stage_vla.runtime.v1":
            raise ValueError("Unsupported runtime configuration schema")

        known = {
            "schema",
            "command",
            "robot",
            "seed",
            "use_vision",
            "record_video",
            "output_dir",
            "video",
        }
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"Unknown runtime fields: {sorted(unknown)}")

        video = payload.get("video", {})
        output_dir = Path(payload.get("output_dir", "output"))
        if not output_dir.is_absolute():
            output_dir = (config_path.parent / output_dir).resolve()

        config = cls(
            command=str(payload.get("command", cls.command)).strip(),
            robot=str(payload.get("robot", cls.robot)).strip().lower(),
            seed=int(payload.get("seed", cls.seed)),
            use_vision=bool(payload.get("use_vision", cls.use_vision)),
            record_video=bool(
                payload.get("record_video", cls.record_video)
            ),
            output_dir=output_dir,
            video_width=int(video.get("width", cls.video_width)),
            video_height=int(video.get("height", cls.video_height)),
            video_fps=float(video.get("fps", cls.video_fps)),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.command:
            raise ValueError("Runtime command cannot be empty")
        if self.robot != "franka":
            raise ValueError("Only the Franka runtime is currently implemented")
        if self.video_width < 1 or self.video_height < 1:
            raise ValueError("Video dimensions must be positive")
        if self.video_fps <= 0.0:
            raise ValueError("Video fps must be positive")

