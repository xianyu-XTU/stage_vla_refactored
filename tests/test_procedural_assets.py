import tempfile
import unittest
from pathlib import Path

from simulation.procedural_assets import build_carrot_asset
from simulation.ycb_assets import get_physics_ycb_asset


class ProceduralAssetTests(unittest.TestCase):
    def test_carrot_has_rigid_body_mass_and_collision(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("pxr is only available in the Isaac Sim Python runtime")

        profile = get_physics_ycb_asset("carrot")
        with tempfile.TemporaryDirectory() as directory:
            path = build_carrot_asset(Path(directory) / "carrot.usd")
            stage = Usd.Stage.Open(str(path))
            root = stage.GetDefaultPrim()
            body = stage.GetPrimAtPath("/Carrot/Body")
            collider = stage.GetPrimAtPath("/Carrot/GraspCollider")

            self.assertTrue(root.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(root.HasAPI(UsdPhysics.MassAPI))
            self.assertTrue(body.IsA(UsdGeom.Cone))
            self.assertFalse(body.HasAPI(UsdPhysics.CollisionAPI))
            self.assertTrue(collider.IsA(UsdGeom.Cube))
            self.assertTrue(collider.HasAPI(UsdPhysics.CollisionAPI))
            self.assertEqual(profile.procedural_kind, "carrot")
            self.assertFalse(profile.stackable)


if __name__ == "__main__":
    unittest.main()
