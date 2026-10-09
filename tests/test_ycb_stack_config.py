import unittest

from task.two_cube_stack import ycb_stack_config


class YCBStackConfigTests(unittest.TestCase):
    def test_real_object_height_sets_stack_targets(self):
        config = ycb_stack_config((0.067, 0.068, 0.102))

        self.assertAlmostEqual(config.object_height_m, 0.102)
        self.assertAlmostEqual(config.stack_center_separation_m, 0.071)
        self.assertAlmostEqual(config.align_height_m, 0.086)

    def test_release_requires_tight_centroid_alignment(self):
        config = ycb_stack_config((0.067, 0.068, 0.102))

        self.assertLessEqual(config.align_xy_m, 0.005)
        self.assertLessEqual(config.release_xy_m, 0.008)
        self.assertGreaterEqual(config.align_height_tolerance_m, 0.010)
        self.assertGreaterEqual(config.descend_height_tolerance_m, 0.010)
        self.assertGreaterEqual(config.stable_steps, 8)

    def test_lift_height_can_follow_object_profile(self):
        config = ycb_stack_config(
            (0.096, 0.058, 0.191),
            lift_height_m=0.040,
        )

        self.assertEqual(config.lift_height_m, 0.040)

    def test_release_tolerance_can_follow_object_profile(self):
        config = ycb_stack_config(
            (0.197, 0.074, 0.039),
            release_xy_m=0.015,
        )

        self.assertEqual(config.release_xy_m, 0.015)


if __name__ == "__main__":
    unittest.main()
