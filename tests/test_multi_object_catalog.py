import unittest

from task.multi_object_catalog import (
    MULTI_OBJECT_TASKS,
    get_multi_object_task,
)
from simulation.multi_object_environment import (
    BIN_INNER_HALF_EXTENTS_XY,
    BIN_POSITIONS,
    _initial_force,
    placement_release_height,
    transport_handoff_lift_height,
)
from simulation.ycb_assets import get_physics_ycb_asset


class MultiObjectCatalogTests(unittest.TestCase):
    def test_bins_are_separate_and_inside_the_franka_work_area(self):
        left_x = BIN_POSITIONS["left"][0]
        right_x = BIN_POSITIONS["right"][0]
        self.assertGreater(
            right_x - left_x,
            2.0 * BIN_INNER_HALF_EXTENTS_XY[0],
        )
        self.assertLessEqual(right_x, 0.60)

    def test_catalog_covers_five_distinct_task_structures(self):
        self.assertEqual(
            set(MULTI_OBJECT_TASKS),
            {
                "sort-grocery-tool",
                "clean-table-left",
                "select-groceries",
                "pack-in-order",
                "cross-sort",
            },
        )

    def test_selective_task_leaves_clamp_unassigned(self):
        task = get_multi_object_task("select-groceries")
        placed = {item.object_name for item in task.placements}
        self.assertEqual(placed, {"tomato_soup_can", "sugar_box"})
        self.assertNotIn("large_clamp", placed)

    def test_selective_task_keeps_tall_box_away_from_far_bin_edge(self):
        task = get_multi_object_task("select-groceries")
        sugar_placement = next(
            item for item in task.placements if item.object_name == "sugar_box"
        )
        self.assertEqual(sugar_placement.slot_xy_m, (-0.070, 0.0))
        self.assertEqual(task.placements[0].object_name, "sugar_box")

    def test_ordered_task_preserves_instruction_order(self):
        task = get_multi_object_task("pack-in-order")
        self.assertEqual(
            tuple(item.object_name for item in task.placements),
            ("large_clamp", "sugar_box", "tomato_soup_can"),
        )

    def test_far_side_right_bin_slots_use_reachable_x_offset(self):
        for task_name in ("pack-in-order", "cross-sort"):
            task = get_multi_object_task(task_name)
            tomato = next(
                item
                for item in task.placements
                if item.object_name == "tomato_soup_can"
            )
            self.assertEqual(tomato.slot_xy_m[0], -0.070)
            self.assertGreater(tomato.slot_xy_m[1], 0.0)

    def test_sort_task_uses_both_baskets(self):
        task = get_multi_object_task("sort-grocery-tool")
        self.assertEqual(
            {item.target_bin for item in task.placements},
            {"left", "right"},
        )

    def test_release_height_accounts_for_tall_objects(self):
        can_height = placement_release_height(
            get_physics_ycb_asset("tomato_soup_can")
        )
        box_height = placement_release_height(
            get_physics_ycb_asset("sugar_box")
        )
        self.assertGreaterEqual(can_height, 0.140)
        self.assertEqual(box_height, 0.195)
        self.assertGreater(box_height, can_height)

    def test_tall_box_uses_shorter_transport_handoff_lift(self):
        box = get_physics_ycb_asset("sugar_box")
        can = get_physics_ycb_asset("tomato_soup_can")
        self.assertEqual(transport_handoff_lift_height(box), 0.010)
        self.assertEqual(transport_handoff_lift_height(can), 0.050)

    def test_tall_box_uses_minimum_twenty_newton_grip(self):
        box = get_physics_ycb_asset("sugar_box")
        self.assertEqual(_initial_force(box), 20.0)
        self.assertEqual(box.grasp_height_ratio, 0.7)
        self.assertEqual(box.transport_translation_limit_m, 0.005)
        self.assertEqual(box.carry_leveling_max_angle_rad, 0.0)
        self.assertEqual(box.placement_align_height_tolerance_m, 0.025)


if __name__ == "__main__":
    unittest.main()
