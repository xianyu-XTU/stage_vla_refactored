import tempfile
import unittest
from pathlib import Path

import torch

from training import ActionDataset, BehaviorCloningTrainer


class TrainingTests(unittest.TestCase):
    def test_dataset_rejects_missing_action_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            torch.save(
                {
                    "observations": torch.zeros((4, 52)),
                    "metadata": {},
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "needs"):
                ActionDataset.load(path, 52)

    def test_one_epoch_writes_separate_checkpoint(self):
        dataset = ActionDataset(
            observations=torch.zeros((4, 52)),
            actions=torch.zeros((4, 5)),
        )
        trainer = BehaviorCloningTrainer("REACH", device="cpu")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "reach_trained.pt"
            result = trainer.train(
                dataset,
                output,
                epochs=1,
                batch_size=2,
            )
            self.assertTrue(output.is_file())
            self.assertEqual(result.samples, 4)
            self.assertGreaterEqual(result.final_loss, 0.0)


if __name__ == "__main__":
    unittest.main()

