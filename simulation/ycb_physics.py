"""Build physics wrappers for YCB assets that only contain visual meshes."""

from __future__ import annotations

from pathlib import Path


def build_mesh_collision_wrapper(
    source_usd: str | Path,
    output_usd: str | Path,
    *,
    mass_kg: float,
    center_of_mass_xyz_m=(0.0, 0.0, 0.0),
    approximation="convexDecomposition",
) -> Path:
    """Reference a visual USD and add a dynamic convex mesh collision."""

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    source = Path(source_usd).expanduser().resolve()
    output = Path(output_usd).expanduser().resolve()
    center_of_mass = tuple(float(value) for value in center_of_mass_xyz_m)

    if not source.is_file():
        raise FileNotFoundError(f"YCB visual USD is missing: {source}")
    if float(mass_kg) <= 0.0:
        raise ValueError("YCB object mass must be positive")
    if len(center_of_mass) != 3:
        raise ValueError("Center of mass must contain three values")
    if approximation not in {"convexHull", "convexDecomposition"}:
        raise ValueError("Unsupported mesh collision approximation")

    source_stage = Usd.Stage.Open(str(source))
    if source_stage is None or not source_stage.GetDefaultPrim().IsValid():
        raise ValueError(f"YCB visual USD has no default prim: {source}")

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Object")
    stage.SetDefaultPrim(root.GetPrim())

    visual = UsdGeom.Xform.Define(stage, "/Object/Visual").GetPrim()
    visual.GetReferences().AddReference(
        Sdf.Reference(
            source.as_posix(),
            source_stage.GetDefaultPrim().GetPath(),
        )
    )

    collision_meshes = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
            approximation
        )
        collision_meshes += 1

    if collision_meshes == 0:
        raise ValueError(f"YCB visual USD contains no mesh: {source}")

    rigid_body = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    rigid_body.CreateRigidBodyEnabledAttr(True)
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(float(mass_kg))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*center_of_mass))
    root.GetPrim().SetCustomDataByKey("stageVlaCollision", approximation)

    output.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(output)):
        raise OSError(f"Failed to export YCB physics wrapper: {output}")

    saved_stage = Usd.Stage.Open(str(output))
    saved_visual = saved_stage.GetPrimAtPath("/Object/Visual")
    relative_source = Path("../Axis_Aligned") / source.name
    references = saved_visual.GetReferences()
    references.ClearReferences()
    references.AddReference(
        Sdf.Reference(
            relative_source.as_posix(),
            source_stage.GetDefaultPrim().GetPath(),
        )
    )
    saved_stage.GetRootLayer().Save()
    return output


def ensure_generated_physics_asset(asset, asset_root=None) -> Path:
    """Create a configured mesh-collision wrapper and return its path."""

    if asset.procedural_kind == "carrot":
        from simulation.procedural_assets import build_carrot_asset

        return build_carrot_asset(asset.physics_path(asset_root))

    if not asset.generated_physics:
        return asset.physics_path(asset_root)

    source = asset.visual_path(asset_root)
    output = asset.physics_path(asset_root)
    return build_mesh_collision_wrapper(
        source,
        output,
        mass_kg=asset.mass_kg,
        center_of_mass_xyz_m=asset.center_of_mass_xyz_m,
        approximation=asset.collision_approximation,
    )


__all__ = ["build_mesh_collision_wrapper", "ensure_generated_physics_asset"]
