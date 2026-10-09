import unittest

from agent import StageVLAAgent


class _StateReader:
    object_asset_name = "cube_2"
    support_asset_name = "cube_1"


class _Runtime:
    state_reader = _StateReader()


class _ActionInterface:
    runtime = _Runtime()

    def two_cube_stack_task(self, **kwargs):
        return kwargs


class AgentTests(unittest.TestCase):
    def test_inside_placement_is_not_sent_to_stack_runtime(self):
        with self.assertRaisesRegex(ValueError, "only supports stacking"):
            StageVLAAgent().create_two_cube_task(
                _ActionInterface(),
                "PLACE_INSIDE(object=cube_2,target=cube_1)",
            )


if __name__ == "__main__":
    unittest.main()

