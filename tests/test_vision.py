import unittest

import numpy as np
import torch

from vision import (
    CameraCalibration,
    ColorDepthDetector,
    ColorDepthRecognitionBackend,
    CompactRGBDNetwork,
    Detection,
    ObjectRecognitionModule,
    SceneState,
    StaticRecognitionBackend,
    VisionFrame,
    VisionService,
    VisionStateAdapter,
    YoloRGBDDetector,
    create_contour_yolo_detector,
    create_semantic_yolo_detector,
    create_yolo_cube_detector,
    create_default_color_depth_detector,
    decode_output,
    pack_rgbd,
)


def synthetic_rgbd():
    rgb = np.zeros((64, 80, 3), dtype=np.uint8)
    rgb[8:24, 10:28] = (220, 35, 35)
    rgb[34:54, 44:68] = (35, 75, 220)
    depth = np.full((64, 80), 0.75, dtype=np.float32)
    intrinsic = np.array(
        ((100.0, 0.0, 39.5), (0.0, 100.0, 31.5), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    calibration = CameraCalibration(intrinsic, np.eye(4, dtype=np.float64))
    return rgb, depth, calibration


class VisionTests(unittest.TestCase):
    def test_calibration_scalar_and_vector_projection_match(self):
        _rgb, _depth, calibration = synthetic_rgbd()
        pixels = np.array(((10.0, 12.0), (39.5, 31.5)), dtype=np.float64)
        depths = np.array((0.5, 1.0), dtype=np.float64)

        projected = calibration.deproject_pixels(pixels, depths)

        expected = np.stack(
            [
                calibration.deproject_pixel(pixel, depth)
                for pixel, depth in zip(pixels, depths, strict=True)
            ]
        )
        self.assertTrue(np.array_equal(projected, expected))

    def test_color_depth_backend_detects_two_labels(self):
        rgb, depth, calibration = synthetic_rgbd()
        service = VisionService(
            ObjectRecognitionModule(
                ColorDepthRecognitionBackend(ColorDepthDetector(min_pixels=12))
            )
        )

        result = service.observe(
            VisionFrame(rgb, depth, calibration, frame_id="synthetic"),
            candidate_labels=("cube_2", "cube_1"),
            require_all=True,
        )

        self.assertEqual(
            tuple(detection.label for detection in result.detections),
            ("cube_2", "cube_1"),
        )
        self.assertEqual(result.scene.frame_id, "synthetic")
        self.assertEqual(result.source, "compact_color_depth")

    def test_cube_detection_keeps_disconnected_color_regions(self):
        rgb, depth, calibration = synthetic_rgbd()
        rgb[8:24, 18:20] = 0
        detector = ColorDepthDetector(min_pixels=200)

        cube = detector.detect_one(rgb, depth, calibration, "cube_2", "red")
        can = detector.detect_one(
            rgb,
            depth,
            calibration,
            "tomato_soup_can",
            "red",
        )

        self.assertIsNotNone(cube)
        self.assertIsNone(can)

    def test_default_cube_detector_applies_current_camera_biases(self):
        detector = create_default_color_depth_detector()

        self.assertIn("cube_2", detector.label_position_bias_m)
        self.assertIn("cube_1", detector.label_position_bias_m)
        self.assertEqual(detector.min_pixels, 16)
        self.assertEqual(detector.confidence_floor, 0.50)

    def test_service_filters_low_confidence_and_can_require_all(self):
        backend = StaticRecognitionBackend(
            (
                Detection("object", (0.1, 0.2, 0.3), 0.0, 0.9),
                Detection("target", (0.4, 0.5, 0.6), 0.0, 0.2),
            )
        )
        service = VisionService(
            ObjectRecognitionModule(backend, confidence_floor=0.5)
        )

        result = service.observe(VisionFrame(object()))
        self.assertEqual(tuple(result.scene.by_label()), ("object",))
        self.assertEqual(
            result.diagnostics["rejected_low_confidence"], ("target",)
        )
        with self.assertRaisesRegex(ValueError, "Missing required detections"):
            service.observe(
                VisionFrame(object()),
                candidate_labels=("object", "target"),
                require_all=True,
            )

    def test_state_adapter_preserves_legacy_object_support_contract(self):
        detections = (
            Detection("object", (0.1, 0.2, 0.3), 0.1, 0.9),
            Detection("support", (0.4, 0.5, 0.6), 0.2, 0.8),
        )
        scene = SceneState(detections)

        pair = VisionStateAdapter("object", "support").from_detections(
            scene.detections
        )

        self.assertEqual(pair.object_detection.label, "object")
        self.assertEqual(pair.support_detection.label, "support")

    def test_compact_network_contract(self):
        rgb = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        depth = np.ones((2, 128, 128), dtype=np.float32)
        packed = pack_rgbd(rgb, depth)
        output = CompactRGBDNetwork()(packed)
        positions, confidence = decode_output(output)

        self.assertEqual(tuple(packed.shape), (2, 4, 128, 128))
        self.assertEqual(tuple(positions.shape), (2, 2, 3))
        self.assertEqual(tuple(confidence.shape), (2, 2))

    def test_yolo_adapter_decodes_mask_without_ultralytics_import(self):
        rgb, depth, calibration = synthetic_rgbd()

        class Boxes:
            cls = torch.tensor((0.0, 1.0))
            conf = torch.tensor((0.95, 0.90))

        class Masks:
            data = torch.from_numpy(
                np.stack(
                    (
                        np.pad(
                            np.ones((16, 18), dtype=np.float32),
                            ((8, 40), (10, 52)),
                        ),
                        np.pad(
                            np.ones((20, 24), dtype=np.float32),
                            ((34, 10), (44, 12)),
                        ),
                    )
                )
            )

        class Result:
            boxes = Boxes()
            masks = Masks()
            names = {0: "red_cube", 1: "blue_cube"}

        class Model:
            def predict(self, **kwargs):
                self.kwargs = kwargs
                return (Result(),)

        detector = create_yolo_cube_detector(model=Model(), device="cpu")
        detections = detector.detect_one(rgb, depth, calibration=calibration)

        self.assertEqual(
            tuple(detection.label for detection in detections),
            ("cube_2", "cube_1"),
        )
        self.assertTrue(
            all(np.isfinite(detection.position_xyz_m).all() for detection in detections)
        )

    def test_contour_yolo_input_is_independent_of_rgb_color(self):
        rgb, depth, _calibration = synthetic_rgbd()
        recolored = rgb[..., ::-1].copy()
        detector = create_contour_yolo_detector(
            checkpoint=None,
            labels=("object",),
            model=object(),
            device="cpu",
        )

        original_input = detector.prepare_model_input(rgb, depth)
        recolored_input = detector.prepare_model_input(recolored, depth)

        self.assertTrue(np.array_equal(original_input, recolored_input))

    def test_contour_yolo_preserves_multiple_instances_of_one_class(self):
        rgb, depth, calibration = synthetic_rgbd()

        class Boxes:
            cls = torch.tensor((0.0, 0.0))
            conf = torch.tensor((0.93, 0.88))

        class Masks:
            data = torch.from_numpy(
                np.stack(
                    (
                        np.pad(
                            np.ones((16, 18), dtype=np.float32),
                            ((8, 40), (10, 52)),
                        ),
                        np.pad(
                            np.ones((20, 24), dtype=np.float32),
                            ((34, 10), (44, 12)),
                        ),
                    )
                )
            )

        class Result:
            boxes = Boxes()
            masks = Masks()
            names = {0: "cube"}

        class Model:
            def predict(self, **_kwargs):
                return (Result(),)

        detector = create_contour_yolo_detector(
            checkpoint=None,
            labels=("cube",),
            model=Model(),
            device="cpu",
        )
        detections = detector.detect_one(rgb, depth, calibration=calibration)
        scene = SceneState(detections)

        self.assertEqual(tuple(item.label for item in detections), ("cube_1", "cube_2"))
        self.assertEqual(tuple(item.category for item in detections), ("cube", "cube"))
        self.assertEqual(len(scene.by_class()["cube"]), 2)

    def test_semantic_yolo_merges_color_aliases_into_one_class(self):
        rgb, depth, calibration = synthetic_rgbd()

        class Boxes:
            cls = torch.tensor((0.0, 1.0))
            conf = torch.tensor((0.93, 0.88))

        class Masks:
            data = torch.from_numpy(
                np.stack(
                    (
                        np.pad(
                            np.ones((16, 18), dtype=np.float32),
                            ((8, 40), (10, 52)),
                        ),
                        np.pad(
                            np.ones((20, 24), dtype=np.float32),
                            ((34, 10), (44, 12)),
                        ),
                    )
                )
            )

        class Result:
            boxes = Boxes()
            masks = Masks()
            names = {0: "red_cube", 1: "blue_cube"}

        class Model:
            def predict(self, **_kwargs):
                return (Result(),)

        detector = create_semantic_yolo_detector(
            checkpoint=None,
            labels=("cube",),
            class_name_map={"red_cube": "cube", "blue_cube": "cube"},
            model=Model(),
            device="cpu",
        )
        detections = detector.detect_one(rgb, depth, calibration=calibration)

        self.assertEqual(tuple(item.label for item in detections), ("cube_1", "cube_2"))
        self.assertEqual(tuple(item.category for item in detections), ("cube", "cube"))


if __name__ == "__main__":
    unittest.main()
