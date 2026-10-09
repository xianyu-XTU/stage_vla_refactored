import unittest

import torch

from action.franka.controller.franka_controller import FrankaController


class FrankaControllerTests(unittest.TestCase):
    def test_default_translation_limit_is_preserved(self):
        controller = FrankaController(device="cpu")
        action = torch.tensor([[1.0, 0.0, 0.0, 0.0, -1.0]])

        command = controller.to_isaac_action("TRANSPORT", action)

        self.assertAlmostEqual(command[0, 0].item(), 0.005)

    def test_translation_limit_can_be_overridden_per_action(self):
        controller = FrankaController(
            device="cpu",
            translation_limits_m={"transport": 0.002},
        )
        action = torch.tensor([[1.0, 0.0, 0.0, 0.0, -1.0]])

        command = controller.to_isaac_action("TRANSPORT", action)

        self.assertAlmostEqual(command[0, 0].item(), 0.002)

    def test_invalid_translation_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            FrankaController(
                device="cpu",
                translation_limits_m={"TRANSPORT": 0.0},
            )


if __name__ == "__main__":
    unittest.main()
