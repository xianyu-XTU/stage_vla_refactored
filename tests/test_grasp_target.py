import math
import unittest

import torch

from action.franka.observation.grasp_target import oriented_grasp_target


class GraspTargetTests(unittest.TestCase):
    def test_centroid_ratio_keeps_center_of_mass(self):
        position = torch.tensor([[0.4, -0.1, 0.05]])
        quaternion = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

        target = oriented_grasp_target(
            position,
            quaternion,
            0.10,
            0.5,
            "z",
        )

        torch.testing.assert_close(target, position)

    def test_tall_object_target_follows_local_upright_axis(self):
        half_sqrt = math.sqrt(0.5)
        position = torch.tensor([[0.4, -0.1, 0.09]])
        quaternion = torch.tensor([[half_sqrt, 0.0, 0.0, half_sqrt]])

        target = oriented_grasp_target(
            position,
            quaternion,
            0.18,
            0.8,
            "y",
        )

        expected = position + torch.tensor([[0.0, 0.0, 0.054]])
        torch.testing.assert_close(target, expected, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
