"""Inspect a semantic instance-segmentation dataset or explicitly train YOLO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vision.training import SemanticYoloTrainer, SemanticYoloTrainingConfig


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "config" / "vision" / "semantic_objects.yaml",
    )
    parser.add_argument("--model", default="yolo26n-seg.pt")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output" / "vision_training",
    )
    parser.add_argument("--name", default="semantic_objects")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--train",
        action="store_true",
        help="start training; without this flag the program only validates data",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    config = SemanticYoloTrainingConfig(
        data=arguments.data,
        model=arguments.model,
        output_dir=arguments.output_dir,
        run_name=arguments.name,
        epochs=arguments.epochs,
        image_size=arguments.image_size,
        batch_size=arguments.batch_size,
        device=arguments.device,
        workers=arguments.workers,
        seed=arguments.seed,
        patience=arguments.patience,
    )
    trainer = SemanticYoloTrainer(config)
    report = trainer.inspect()
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    if not arguments.train:
        print("Dataset check passed. Training was not started; add --train to start it.")
        return

    print("Dataset check passed. Starting semantic YOLO training...")
    trainer.train()


if __name__ == "__main__":
    main()
