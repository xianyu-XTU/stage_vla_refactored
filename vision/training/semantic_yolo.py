"""Validated training boundary for color-invariant semantic YOLO models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

import yaml


IMAGE_SUFFIXES = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)
COLOR_TOKENS = frozenset(
    {
        "black",
        "blue",
        "brown",
        "cyan",
        "gold",
        "gray",
        "green",
        "grey",
        "orange",
        "pink",
        "purple",
        "red",
        "silver",
        "white",
        "yellow",
    }
)


@dataclass(frozen=True)
class DatasetReport:
    config_path: Path
    dataset_root: Path
    class_names: tuple[str, ...]
    image_counts: dict[str, int]
    labeled_image_counts: dict[str, int]
    instance_counts: dict[str, int]

    @property
    def total_images(self) -> int:
        return sum(self.image_counts.values())

    @property
    def total_instances(self) -> int:
        return sum(self.instance_counts.values())

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["config_path"] = str(self.config_path)
        result["dataset_root"] = str(self.dataset_root)
        result["total_images"] = self.total_images
        result["total_instances"] = self.total_instances
        return result


@dataclass(frozen=True)
class SemanticYoloTrainingConfig:
    data: Path
    model: str = "yolo26n-seg.pt"
    output_dir: Path = Path("output/vision_training")
    run_name: str = "semantic_objects"
    epochs: int = 100
    image_size: int = 640
    batch_size: int = 16
    device: str = "0"
    workers: int = 8
    seed: int = 42
    patience: int = 30

    def validate(self) -> None:
        if not str(self.model).strip():
            raise ValueError("model cannot be empty")
        if not self.run_name or self.run_name.strip() != self.run_name:
            raise ValueError("run_name must be a non-empty trimmed string")
        for name, value in (
            ("epochs", self.epochs),
            ("image_size", self.image_size),
            ("batch_size", self.batch_size),
            ("workers", self.workers),
        ):
            if int(value) < 1:
                raise ValueError(f"{name} must be positive")
        if int(self.patience) < 0:
            raise ValueError("patience cannot be negative")

    def training_arguments(self, resolved_data: Path) -> dict[str, object]:
        self.validate()
        return {
            "data": str(resolved_data),
            "epochs": int(self.epochs),
            "imgsz": int(self.image_size),
            "batch": int(self.batch_size),
            "device": self.device,
            "workers": int(self.workers),
            "project": str(self.output_dir.resolve()),
            "name": self.run_name,
            "seed": int(self.seed),
            "patience": int(self.patience),
            "task": "segment",
            "hsv_h": 0.10,
            "hsv_s": 0.90,
            "hsv_v": 0.50,
            "degrees": 20.0,
            "translate": 0.15,
            "scale": 0.50,
            "fliplr": 0.50,
            "flipud": 0.10,
            "mosaic": 1.0,
            "mixup": 0.10,
            "copy_paste": 0.20,
            "plots": True,
        }


def _load_yaml(path: Path) -> dict:
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid dataset YAML: {path}") from error
    if not isinstance(content, dict):
        raise ValueError("Dataset YAML must contain a mapping")
    return content


def _class_names(raw_names) -> tuple[str, ...]:
    if isinstance(raw_names, dict):
        try:
            indices = sorted(int(index) for index in raw_names)
        except (TypeError, ValueError) as error:
            raise ValueError("Dataset class indices must be integers") from error
        if indices != list(range(len(indices))):
            raise ValueError("Dataset class indices must start at 0 and be contiguous")
        names = tuple(
            str(raw_names[index] if index in raw_names else raw_names[str(index)])
            for index in indices
        )
    elif isinstance(raw_names, (list, tuple)):
        names = tuple(str(name) for name in raw_names)
    else:
        raise ValueError("Dataset YAML needs names as a list or indexed mapping")

    if not names or any(not name or name.strip() != name for name in names):
        raise ValueError("Dataset class names must be non-empty trimmed strings")
    if len(names) != len(set(names)):
        raise ValueError("Dataset class names must be unique")
    for name in names:
        tokens = set(re.split(r"[_\-\s]+", name.lower()))
        colors = sorted(tokens & COLOR_TOKENS)
        if colors:
            raise ValueError(
                f"Class {name!r} contains color token {colors[0]!r}; "
                "use the object identity only"
            )
    return names


def _resolve_root(config_path: Path, raw_root) -> Path:
    root = Path(raw_root) if raw_root else config_path.parent
    if not root.is_absolute():
        root = config_path.parent / root
    return root.expanduser().resolve()


def _split_directories(dataset_root: Path, raw_split) -> tuple[Path, ...]:
    entries = raw_split if isinstance(raw_split, (list, tuple)) else (raw_split,)
    directories = []
    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("Dataset split paths must be non-empty strings")
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = dataset_root / path
        path = path.resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Dataset split directory does not exist: {path}")
        directories.append(path)
    return tuple(directories)


def _label_path(image_path: Path, dataset_root: Path, split_name: str) -> Path:
    relative = image_path.relative_to(dataset_root)
    parts = list(relative.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return (dataset_root.joinpath(*parts)).with_suffix(".txt")
    return dataset_root / "labels" / split_name / f"{image_path.stem}.txt"


def _validate_label_file(path: Path, class_count: int) -> int:
    instances = 0
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 7 or (len(fields) - 1) % 2:
            raise ValueError(
                f"{path}:{line_number} is not a YOLO segmentation polygon"
            )
        try:
            class_value = float(fields[0])
            coordinates = tuple(float(value) for value in fields[1:])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number} contains non-numeric data") from error
        class_id = int(class_value)
        if class_value != class_id or not 0 <= class_id < class_count:
            raise ValueError(f"{path}:{line_number} has invalid class id {fields[0]}")
        if any(not 0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"{path}:{line_number} has coordinates outside [0, 1]")
        instances += 1
    return instances


def inspect_segmentation_dataset(config_path) -> DatasetReport:
    """Validate semantic class names and YOLO polygon annotations without training."""

    config_path = Path(config_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    content = _load_yaml(config_path)
    names = _class_names(content.get("names"))
    if "nc" in content and int(content["nc"]) != len(names):
        raise ValueError("Dataset nc does not match the number of class names")
    root = _resolve_root(config_path, content.get("path"))

    image_counts = {}
    labeled_counts = {}
    instance_counts = {}
    for split_name in ("train", "val", "test"):
        raw_split = content.get(split_name)
        if raw_split is None:
            if split_name == "test":
                continue
            raise ValueError(f"Dataset YAML is missing the {split_name!r} split")
        images = []
        for directory in _split_directories(root, raw_split):
            images.extend(
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        images = sorted(set(images))
        if not images:
            raise ValueError(f"Dataset {split_name!r} split contains no images")

        labeled = 0
        instances = 0
        for image_path in images:
            label_path = _label_path(image_path, root, split_name)
            if not label_path.is_file():
                continue
            labeled += 1
            instances += _validate_label_file(label_path, len(names))
        if instances == 0:
            raise ValueError(f"Dataset {split_name!r} split contains no instances")
        image_counts[split_name] = len(images)
        labeled_counts[split_name] = labeled
        instance_counts[split_name] = instances

    return DatasetReport(
        config_path=config_path,
        dataset_root=root,
        class_names=names,
        image_counts=image_counts,
        labeled_image_counts=labeled_counts,
        instance_counts=instance_counts,
    )


class SemanticYoloTrainer:
    def __init__(self, config: SemanticYoloTrainingConfig) -> None:
        if not isinstance(config, SemanticYoloTrainingConfig):
            raise TypeError("config must be SemanticYoloTrainingConfig")
        config.validate()
        self.config = config

    def inspect(self) -> DatasetReport:
        return inspect_segmentation_dataset(self.config.data)

    def _write_resolved_dataset(self, report: DatasetReport) -> Path:
        source = _load_yaml(report.config_path)
        source["path"] = str(report.dataset_root)
        output = (
            self.config.output_dir.resolve()
            / self.config.run_name
            / "dataset.resolved.yaml"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            yaml.safe_dump(source, sort_keys=False, allow_unicode=False),
            encoding="utf-8",
        )
        return output

    def train(self):
        """Start YOLO training after preflight; callers must opt in explicitly."""

        report = self.inspect()
        resolved_data = self._write_resolved_dataset(report)
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Vision training requires the optional ultralytics package"
            ) from error
        model = YOLO(self.config.model)
        return model.train(**self.config.training_arguments(resolved_data))
