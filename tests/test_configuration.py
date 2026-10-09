import unittest
from pathlib import Path

from configuration import RuntimeConfig


class ConfigurationTests(unittest.TestCase):
    def test_default_runtime_config(self):
        path = Path(__file__).resolve().parents[1] / "config" / "runtime.json"
        config = RuntimeConfig.load(path)
        self.assertEqual(config.robot, "franka")
        self.assertEqual(config.seed, 61081)
        self.assertEqual(config.output_dir, path.parent.parent / "output")


if __name__ == "__main__":
    unittest.main()

