import math
import unittest

import torch

from action.franka.controller.upright import (
    object_upright_axis_angle_xyzw,
)


class UprightControllerTests(unittest.TestCase):
    def test_upright_local_y_needs_no_correction(self):
        half_sqrt = math.sqrt(0.5)
        quaternion = torch.tensor([[half_sqrt, 0.0, 0.0, half_sqrt]])

        correction = object_upright_axis_angle_xyzw(
            quaternion,
            local_up_axis="y",
        )

        torch.testing.assert_close(correction, torch.zeros((1, 2)), atol=1e-6, rtol=0)

    def test_tilt_correction_is_bounded(self):
        correction = object_upright_axis_angle_xyzw(
            torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            local_up_axis="y",
            max_angle_rad=0.02,
        )

        self.assertAlmostEqual(correction.norm().item(), 0.02, places=6)


if __name__ == "__main__":
    unittest.main()
