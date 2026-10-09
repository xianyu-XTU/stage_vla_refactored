import tempfile
import unittest
from pathlib import Path

from simulation.ycb_assets import get_ycb_asset
from simulation.ycb_physics import build_mesh_collision_wrapper


class YCBPhysicsWrapperTests(unittest.TestCase):
    def test_banana_wrapper_contains_rigid_body_mass_and_collision(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("pxr is only available in the Isaac Sim Python runtime")

        asset = get_ycb_asset("011_banana")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Generated_Physics" / "011_banana.usd"
            output.parent.mkdir(parents=True)
            visual_copy = output.parent.parent / "Axis_Aligned"
            visual_copy.mkdir()
            source = asset.visual_path()
            (visual_copy / source.name).write_bytes(source.read_bytes())

            build_mesh_collision_wrapper(
                visual_copy / source.name,
                output,
                mass_kg=asset.mass_kg,
                center_of_mass_xyz_m=asset.center_of_mass_xyz_m,
                approximation=asset.collision_approximation,
            )
            stage = Usd.Stage.Open(str(output))
            root = stage.GetDefaultPrim()
            meshes = [
                prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)
            ]

            self.assertTrue(root.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertAlmostEqual(
                UsdPhysics.MassAPI(root).GetMassAttr().Get(),
                asset.mass_kg,
            )
            self.assertTrue(meshes)
            self.assertTrue(
                all(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in meshes)
            )
            layer_text = stage.GetRootLayer().ExportToString()
            self.assertIn("../Axis_Aligned/011_banana.usd", layer_text)


if __name__ == "__main__":
    unittest.main()
