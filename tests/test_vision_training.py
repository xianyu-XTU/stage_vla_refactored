import tempfile
import unittest
from pathlib import Path

import yaml

from vision.training import (
    SemanticYoloTrainer,
    SemanticYoloTrainingConfig,
    inspect_segmentation_dataset,
)


class VisionTrainingTests(unittest.TestCase):
    @staticmethod
    def _write_dataset(directory, names=("cube", "carrot")) -> Path:
        root = Path(directory) / "dataset"
        for split in ("train", "val"):
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / f"{split}.png").write_bytes(b"not-decoded-in-preflight")
            (label_dir / f"{split}.txt").write_text(
                "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n",
                encoding="utf-8",
            )
        config = Path(directory) / "dataset.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "path": "dataset",
                    "train": "images/train",
                    "val": "images/val",
                    "names": list(names),
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return config

    def test_preflight_accepts_semantic_classes_and_polygons(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self._write_dataset(directory)

            report = inspect_segmentation_dataset(config)

            self.assertEqual(report.class_names, ("cube", "carrot"))
            self.assertEqual(report.image_counts, {"train": 1, "val": 1})
            self.assertEqual(report.total_instances, 2)

    def test_preflight_rejects_color_based_class_names(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self._write_dataset(directory, names=("red_cube",))

            with self.assertRaisesRegex(ValueError, "contains color token"):
                inspect_segmentation_dataset(config)

    def test_training_arguments_enable_color_and_geometry_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self._write_dataset(directory)
            config = SemanticYoloTrainingConfig(
                data=data,
                output_dir=Path(directory) / "runs",
                device="cpu",
            )
            trainer = SemanticYoloTrainer(config)
            report = trainer.inspect()
            arguments = config.training_arguments(report.config_path)

            self.assertEqual(arguments["task"], "segment")
            self.assertGreater(arguments["hsv_s"], 0.0)
            self.assertGreater(arguments["copy_paste"], 0.0)


if __name__ == "__main__":
    unittest.main()
