"""Capture and inspect one Isaac Sim RGB-D frame without running a task."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "output" / "vision_check"),
    )
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument(
        "--backend",
        choices=(
            "semantic-yolo",
            "contour-yolo",
            "legacy-yolo-color",
            "color-debug",
        ),
        default="semantic-yolo",
    )
    parser.add_argument("--yolo-checkpoint", type=Path)
    return parser.parse_args()


arguments = parse_arguments()
app_launcher = AppLauncher(headless=arguments.headless, enable_cameras=True)
simulation_app = app_launcher.app


def _save_images(output_dir, rgb, depth_m, masks):
    import cv2
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "rgb.png"), rgb[..., ::-1])

    finite = np.isfinite(depth_m) & (depth_m > 0.0)
    depth_image = np.zeros(depth_m.shape, dtype=np.uint8)
    if finite.any():
        low, high = np.percentile(depth_m[finite], (2.0, 98.0))
        if high <= low:
            high = low + 1.0
        normalized = np.clip((depth_m - low) / (high - low), 0.0, 1.0)
        depth_image[finite] = np.round(normalized[finite] * 255.0).astype(np.uint8)
    cv2.imwrite(str(output_dir / "depth.png"), depth_image)

    for label, mask in masks.items():
        cv2.imwrite(str(output_dir / f"mask_{label}.png"), mask.astype(np.uint8) * 255)


def main() -> None:
    import numpy as np
    import torch

    from simulation import create_two_cube_environment
    from vision import (
        DEFAULT_YOLO_CUBE_CHECKPOINT,
        IsaacCameraReader,
        create_contour_yolo_detector,
        create_default_color_depth_detector,
        create_semantic_yolo_detector,
        create_yolo_cube_detector,
    )

    environment = None
    try:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        environment = create_two_cube_environment(
            device=device,
            use_vision=True,
            record_video=False,
        )
        environment.reset()

        zero_action = torch.zeros((1, 7), dtype=torch.float32, device=device)
        for _ in range(max(arguments.warmup_steps, 0)):
            environment.step(zero_action)

        frames = IsaacCameraReader(environment).read()
        rgb = frames.rgb[0]
        depth_m = frames.depth_m[0]
        calibration = frames.calibrations[0]
        labels = ("cube_2", "cube_1")
        if arguments.backend == "legacy-yolo-color":
            checkpoint = arguments.yolo_checkpoint or DEFAULT_YOLO_CUBE_CHECKPOINT
            detector = create_yolo_cube_detector(checkpoint, device=device)
            detections = {
                detection.label: detection
                for detection in detector.detect_one(
                    rgb,
                    depth_m,
                    calibration=calibration,
                )
            }
            masks = {}
            print(f"Vision backend: legacy color-dependent YOLO ({checkpoint})")
        elif arguments.backend in {"semantic-yolo", "contour-yolo"}:
            if arguments.yolo_checkpoint is None:
                raise ValueError(
                    f"{arguments.backend} requires --yolo-checkpoint"
                )
            if arguments.backend == "semantic-yolo":
                detector = create_semantic_yolo_detector(
                    arguments.yolo_checkpoint,
                    labels=("cube",),
                    device=device,
                )
            else:
                detector = create_contour_yolo_detector(
                    arguments.yolo_checkpoint,
                    labels=("cube",),
                    device=device,
                )
            detections = {
                detection.label: detection
                for detection in detector.detect_one(
                    rgb,
                    depth_m,
                    calibration=calibration,
                )
            }
            masks = {}
            print(f"Vision backend: {arguments.backend} ({arguments.yolo_checkpoint})")
        else:
            detector = create_default_color_depth_detector()
            masks = {
                label: detector.mask_for_label(rgb, label)
                for label in labels
            }
            detections = {
                label: detector.detect_one(rgb, depth_m, calibration, label)
                for label in labels
            }
            print("Vision backend: color-depth")

        output_dir = Path(arguments.output_dir).resolve()
        _save_images(output_dir, rgb, depth_m, masks)

        print(f"RGB shape={rgb.shape} dtype={rgb.dtype}")
        print(
            "RGB channel ranges:",
            tuple(
                (int(rgb[..., channel].min()), int(rgb[..., channel].max()))
                for channel in range(3)
            ),
        )
        print(
            "Depth finite range:",
            (
                float(np.nanmin(depth_m)),
                float(np.nanmax(depth_m)),
            ),
        )
        for label in labels:
            detection = detections.get(label)
            mask = masks.get(label)
            valid = (
                np.zeros(depth_m.shape, dtype=bool)
                if mask is None
                else mask & np.isfinite(depth_m) & (depth_m > 0.05)
            )
            rows, columns = np.nonzero(valid)
            point_summary = None
            if len(columns):
                pixels = np.stack((columns, rows), axis=1).astype(np.float64)
                points = calibration.deproject_pixels(
                    pixels,
                    depth_m[rows, columns],
                )
                low = np.percentile(points, 2.0, axis=0)
                high = np.percentile(points, 98.0, axis=0)
                point_summary = {
                    "median": np.median(points, axis=0).tolist(),
                    "robust_bbox_center": ((low + high) / 2.0).tolist(),
                    "robust_min": low.tolist(),
                    "robust_max": high.tolist(),
                }
            print(
                f"{label}: mask_pixels="
                f"{None if mask is None else int(mask.sum())} "
                f"detection={detection} point_cloud={point_summary}"
            )

        if arguments.backend != "color-debug":
            missing = [label for label in labels if label not in detections]
            if missing:
                raise RuntimeError(f"YOLO did not detect required labels: {missing}")

        scene = environment.unwrapped.scene
        print(
            "Ground truth:",
            {
                label: scene[label].data.root_pos_w[0, :3].detach().cpu().tolist()
                for label in labels
            },
        )
        print(f"Saved visual diagnostics to: {output_dir}")
    finally:
        if environment is not None:
            environment.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
