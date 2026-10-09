import tempfile
import unittest
from pathlib import Path

from simulation.ycb_assets import YCB_ASSETS, get_ycb_asset, list_ycb_assets


class YCBAssetRegistryTests(unittest.TestCase):
    def test_registry_contains_all_copied_objects(self):
        self.assertEqual(len(YCB_ASSETS), 21)
        self.assertEqual(len(list_ycb_assets(physics_ready=True)), 6)
        self.assertEqual(len(list_ycb_assets(physics_ready=False)), 15)

    def test_physics_and_visual_paths_are_separate(self):
        asset = get_ycb_asset("003_cracker_box")
        self.assertTrue(asset.physics_ready)
        self.assertEqual(asset.capability, "physics_ready")
        self.assertNotEqual(asset.visual_reference, asset.physics_reference)

    def test_grasp_and_transport_profiles_follow_object_geometry(self):
        sugar_box = get_ycb_asset("004_sugar_box")
        tomato_can = get_ycb_asset("005_tomato_soup_can")

        self.assertEqual(sugar_box.grasp_height_ratio, 0.7)
        self.assertEqual(tomato_can.grasp_height_ratio, 0.5)
        self.assertEqual(sugar_box.transport_translation_limit_m, 0.005)
        self.assertEqual(tomato_can.transport_translation_limit_m, 0.005)
        self.assertEqual(
            get_ycb_asset("006_mustard_bottle").lift_height_m,
            0.040,
        )

    def test_generated_irregular_object_has_physical_profile(self):
        asset = get_ycb_asset("011_banana")
        self.assertTrue(asset.physics_ready)
        self.assertTrue(asset.generated_physics)
        self.assertEqual(asset.collision_approximation, "convexDecomposition")
        self.assertLess(asset.grasp_width_m, 0.080)
        self.assertEqual(asset.release_xy_tolerance_m, 0.015)

        clamp = get_ycb_asset("051_large_clamp")
        self.assertTrue(clamp.generated_physics)
        self.assertEqual(clamp.grasp_height_ratio, 0.70)
        self.assertLess(clamp.grasp_width_m, 0.080)
        self.assertFalse(clamp.stackable)

    def test_visual_only_asset_rejects_physics_use(self):
        asset = get_ycb_asset("025_mug")
        self.assertEqual(asset.capability, "visual_only")
        with self.assertRaisesRegex(ValueError, "rendering only"):
            asset.physics_path()

    def test_simulation_path_requires_existing_file(self):
        asset = get_ycb_asset("003_cracker_box")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                asset.simulation_path(Path(directory))


if __name__ == "__main__":
    unittest.main()
