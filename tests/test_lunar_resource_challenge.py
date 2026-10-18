import unittest

from task.lunar_resource_challenge import (
    COMPETITION_FIELD_SIZE_M,
    RECOVERY_SLOT_OFFSETS_XY_M,
    RECOVERY_ZONE_CENTER_XY_M,
    RECOVERY_ZONE_HALF_EXTENTS_XY_M,
    RECOVERY_ZONE_SIZE_M,
    RESOURCE_COLORS,
    RESOURCE_MIN_SEPARATION_M,
    RESOURCE_SCENE_NAMES,
    RESOURCE_SIZE_XYZ_M,
    generate_resource_positions,
    get_lunar_round,
    plan_resource_order,
    resource_inside_recovery_zone,
    score_lunar_round,
)


class LunarResourceChallengeTests(unittest.TestCase):
    def test_competition_dimensions_and_resource_count(self):
        self.assertEqual(COMPETITION_FIELD_SIZE_M, (1.0, 0.6))
        self.assertEqual(RECOVERY_ZONE_SIZE_M, (0.20, 0.20))
        self.assertEqual(len(RESOURCE_SCENE_NAMES), 5)
        self.assertEqual(set(RESOURCE_COLORS), {"blue", "yellow"})

    def test_rounds_match_basic_and_challenge_requirements(self):
        self.assertEqual(get_lunar_round("basic").required_resources, 3)
        self.assertEqual(get_lunar_round("challenge").required_resources, 5)

    def test_challenge_layout_is_seeded_separated_and_outside_zone(self):
        positions = generate_resource_positions("challenge", 61081)
        self.assertEqual(positions, generate_resource_positions("challenge", 61081))
        self.assertEqual(len(positions), 5)
        for index, first in enumerate(positions):
            self.assertGreater(
                abs(first[1] - RECOVERY_ZONE_CENTER_XY_M[1]),
                RECOVERY_ZONE_HALF_EXTENTS_XY_M[1],
            )
            for second in positions[index + 1 :]:
                distance = (
                    (first[0] - second[0]) ** 2
                    + (first[1] - second[1]) ** 2
                ) ** 0.5
                self.assertGreaterEqual(distance, RESOURCE_MIN_SEPARATION_M)

    def test_basic_plan_selects_three_resources_with_both_colors(self):
        positions = generate_resource_positions("basic", 61081)
        selected = plan_resource_order("basic", positions)
        self.assertEqual(len(selected), 3)
        self.assertEqual({RESOURCE_COLORS[index] for index in selected}, {"blue", "yellow"})

    def test_challenge_plan_selects_every_resource(self):
        positions = generate_resource_positions("challenge", 61081)
        selected = plan_resource_order("challenge", positions)
        self.assertEqual(set(selected), set(range(5)))

    def test_all_slots_keep_the_complete_cube_inside_the_zone(self):
        half_object = RESOURCE_SIZE_XYZ_M[0] / 2.0
        for slot in RECOVERY_SLOT_OFFSETS_XY_M:
            self.assertLessEqual(
                abs(slot[0]) + half_object,
                RECOVERY_ZONE_HALF_EXTENTS_XY_M[0],
            )
            self.assertLessEqual(
                abs(slot[1]) + half_object,
                RECOVERY_ZONE_HALF_EXTENTS_XY_M[1],
            )

    def test_strict_zone_check_includes_cube_extents(self):
        zone = (0.28, -0.38, -0.001)
        self.assertTrue(
            resource_inside_recovery_zone((0.28, -0.38, 0.0203), zone)
        )
        self.assertFalse(
            resource_inside_recovery_zone((0.38, -0.38, 0.0203), zone)
        )

    def test_scores_follow_five_points_per_resource(self):
        basic = score_lunar_round(
            "basic",
            startup_succeeded=True,
            localized_count=5,
            recovered_indices=(0, 1, 2),
        )
        self.assertEqual(basic["total"], 40)
        self.assertTrue(basic["round_completed"])

        challenge = score_lunar_round(
            "challenge",
            startup_succeeded=True,
            localized_count=5,
            recovered_indices=range(5),
        )
        self.assertEqual(challenge["total"], 60)
        self.assertTrue(challenge["round_completed"])


if __name__ == "__main__":
    unittest.main()
