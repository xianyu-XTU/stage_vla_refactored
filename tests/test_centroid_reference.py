import unittest

import torch

from action.franka.policy.centroid_reference import CentroidReferencePolicy


class CentroidReferencePolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = CentroidReferencePolicy(object_height_m=0.10)
        self.state = {
            "object_position": torch.tensor([[0.42, -0.08, 0.05]]),
            "support_position": torch.tensor([[0.46, 0.09, 0.02]]),
            "end_effector": torch.tensor([[0.42, -0.08, 0.15]]),
            "left_tip": torch.tensor([[0.42, -0.10, 0.06]]),
            "right_tip": torch.tensor([[0.42, -0.06, 0.06]]),
            "grasp_target": torch.tensor([[0.42, -0.08, 0.05]]),
        }

    def test_reach_targets_centroid_with_pregrasp_clearance(self):
        action = self.policy.predict("REACH", self.state, 0.005)

        torch.testing.assert_close(
            action,
            torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]]),
        )

    def test_transport_follows_support_direction(self):
        action = self.policy.predict("TRANSPORT", self.state, 0.002)

        torch.testing.assert_close(
            action,
            torch.tensor([[1.0, 1.0, 1.0, 0.0, -1.0]]),
        )

    def test_align_uses_real_object_height(self):
        action = self.policy.predict("ALIGN", self.state, 0.005)

        self.assertEqual(action[0, 4].item(), -1.0)
        self.assertGreater(action[0, 2].item(), 0.0)
        self.assertAlmostEqual(self.policy.stack_center_separation_m, 0.07)


if __name__ == "__main__":
    unittest.main()
