import unittest

from task.carrot_task_presets import (
    CARROT_TASK_PRESETS,
    get_carrot_task_preset,
)


class CarrotTaskPresetTests(unittest.TestCase):
    def test_task_set_covers_pick_move_place_and_order(self):
        self.assertEqual(
            set(CARROT_TASK_PRESETS),
            {
                "pick-one",
                "move-one",
                "place-one",
                "place-two",
                "place-three",
                "place-three-reverse",
            },
        )
        self.assertEqual(
            CARROT_TASK_PRESETS["pick-one"].action_sequence,
            ("REACH", "GRASP", "LIFT"),
        )
        self.assertEqual(
            CARROT_TASK_PRESETS["place-three-reverse"].object_indices,
            (2, 1, 0),
        )

    def test_single_task_can_select_any_carrot(self):
        preset = get_carrot_task_preset("move-one", carrot_number=3)
        self.assertEqual(preset.object_indices, (2,))
        self.assertEqual(preset.completion, "holding")

    def test_multi_object_task_rejects_carrot_override(self):
        with self.assertRaises(ValueError):
            get_carrot_task_preset("place-two", carrot_number=2)


if __name__ == "__main__":
    unittest.main()
