import unittest

import torch

from action.franka.policy.bin_reference import BinPlacementReferencePolicy
from task.place_in_bin import PlaceInBinConfig, object_inside_bin


class PlaceInBinTests(unittest.TestCase):
    def test_inside_bin_uses_all_three_axes(self):
        config = PlaceInBinConfig()
        support = torch.tensor([[0.46, 0.17, 0.02]])
        state = {
            "support_position": support,
            "object_position": torch.tensor([[0.46, 0.17, 0.08]]),
        }
        self.assertTrue(bool(object_inside_bin(state, config).item()))

        state["object_position"] = torch.tensor([[0.70, 0.17, 0.08]])
        self.assertFalse(bool(object_inside_bin(state, config).item()))

    def test_tall_object_may_protrude_above_bin_rim(self):
        config = PlaceInBinConfig(
            object_height_m=0.176,
            bin_rim_height_m=0.152,
        )
        state = {
            "support_position": torch.tensor([[0.60, 0.18, 0.02]]),
            "object_position": torch.tensor([[0.53, 0.16, 0.20]]),
        }
        self.assertTrue(bool(object_inside_bin(state, config).item()))

    def test_transport_targets_selected_bin_slot(self):
        policy = BinPlacementReferencePolicy(
            target_offset_xy=(0.0, 0.105),
            transport_height_m=0.235,
            release_height_m=0.105,
        )
        state = {
            "object_position": torch.tensor([[0.46, 0.17, 0.255]]),
            "support_position": torch.tensor([[0.46, 0.17, 0.02]]),
            "end_effector": torch.tensor([[0.46, 0.17, 0.30]]),
            "left_tip": torch.tensor([[0.46, 0.15, 0.25]]),
            "right_tip": torch.tensor([[0.46, 0.19, 0.25]]),
            "grasp_target": torch.tensor([[0.46, 0.17, 0.255]]),
        }
        action = policy.predict("TRANSPORT", state, 0.005)
        self.assertAlmostEqual(float(action[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(action[0, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(action[0, 2]), 0.0, places=6)
        self.assertEqual(float(action[0, 4]), -1.0)

    def test_transport_climbs_before_crossing_to_bin(self):
        policy = BinPlacementReferencePolicy(
            target_offset_xy=(0.0, 0.105),
            transport_height_m=0.235,
        )
        state = {
            "object_position": torch.tensor([[0.28, -0.20, 0.10]]),
            "support_position": torch.tensor([[0.68, 0.18, 0.02]]),
            "end_effector": torch.tensor([[0.28, -0.20, 0.20]]),
            "left_tip": torch.tensor([[0.28, -0.22, 0.15]]),
            "right_tip": torch.tensor([[0.28, -0.18, 0.15]]),
            "grasp_target": torch.tensor([[0.28, -0.20, 0.10]]),
        }
        action = policy.predict("TRANSPORT", state, 0.005)
        self.assertAlmostEqual(float(action[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(action[0, 1]), 0.0, places=6)
        self.assertEqual(float(action[0, 2]), 1.0)

    def test_release_opens_without_translating(self):
        policy = BinPlacementReferencePolicy()
        point = torch.tensor([[0.46, 0.17, 0.12]])
        state = {
            "object_position": point,
            "support_position": torch.tensor([[0.46, 0.17, 0.02]]),
            "end_effector": point,
            "left_tip": point,
            "right_tip": point,
            "grasp_target": point,
        }
        action = policy.predict("RELEASE_STABILIZE", state, 0.003)
        self.assertTrue(torch.equal(action[0, :4], torch.zeros(4)))
        self.assertEqual(float(action[0, 4]), 1.0)

    def test_retreat_moves_straight_up(self):
        policy = BinPlacementReferencePolicy()
        state = {
            "object_position": torch.tensor([[0.53, 0.18, 0.10]]),
            "support_position": torch.tensor([[0.60, 0.18, 0.02]]),
            "end_effector": torch.tensor([[0.56, 0.15, 0.20]]),
            "left_tip": torch.tensor([[0.56, 0.13, 0.15]]),
            "right_tip": torch.tensor([[0.56, 0.17, 0.15]]),
            "grasp_target": torch.tensor([[0.53, 0.18, 0.10]]),
        }
        rising = policy.predict("RETREAT", state, 0.005)
        self.assertEqual(float(rising[0, 0]), 0.0)
        self.assertEqual(float(rising[0, 1]), 0.0)
        self.assertAlmostEqual(float(rising[0, 2]), 1.0, places=5)

    def test_reach_uses_safe_height_until_xy_is_aligned(self):
        policy = BinPlacementReferencePolicy(transport_height_m=0.235)
        state = {
            "object_position": torch.tensor([[0.30, -0.18, 0.02]]),
            "support_position": torch.tensor([[0.46, 0.17, 0.02]]),
            "end_effector": torch.tensor([[0.46, 0.06, 0.15]]),
            "left_tip": torch.tensor([[0.46, 0.04, 0.10]]),
            "right_tip": torch.tensor([[0.46, 0.08, 0.10]]),
            "grasp_target": torch.tensor([[0.30, -0.18, 0.02]]),
        }
        action = policy.predict("REACH", state, 0.005)
        self.assertEqual(float(action[0, 2]), 1.0)


if __name__ == "__main__":
    unittest.main()
