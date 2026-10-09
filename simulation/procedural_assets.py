"""Procedural physical assets used when no local USD model is available."""

from __future__ import annotations

from pathlib import Path


def build_carrot_asset(output_usd: str | Path) -> Path:
    """Create a horizontal carrot with a tapered collider and visual leaves."""

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    output = Path(output_usd).expanduser().resolve()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Carrot")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateRigidBodyEnabledAttr(
        True
    )
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(0.080)
    # A solid cone's center of mass is one quarter of its height from the base.
    mass.CreateCenterOfMassAttr(Gf.Vec3f(-0.040, 0.0, 0.0))

    body = UsdGeom.Cone.Define(stage, "/Carrot/Body")
    body.CreateAxisAttr(UsdGeom.Tokens.x)
    body.CreateHeightAttr(0.160)
    body.CreateRadiusAttr(0.026)
    body.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.22, 0.015)])

    # The tapered visual surface makes parallel gripper fingers slide toward
    # the tip. A hidden box is a stable collision proxy for grasp testing.
    collider = UsdGeom.Cube.Define(stage, "/Carrot/GraspCollider")
    collider.CreateSizeAttr(1.0)
    collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    collider_transform = UsdGeom.Xformable(collider.GetPrim())
    collider_transform.AddScaleOp().Set(Gf.Vec3f(0.150, 0.044, 0.044))
    UsdPhysics.CollisionAPI.Apply(
        collider.GetPrim()
    ).CreateCollisionEnabledAttr(True)

    leaf_specs = (
        ((-0.102, -0.010, 0.000), (0.0, 0.0, -18.0)),
        ((-0.102, 0.000, 0.008), (22.0, 0.0, 8.0)),
        ((-0.102, 0.010, -0.006), (-18.0, 0.0, 14.0)),
    )
    for index, (translation, rotation) in enumerate(leaf_specs, start=1):
        leaf = UsdGeom.Capsule.Define(stage, f"/Carrot/Leaf{index}")
        leaf.CreateAxisAttr(UsdGeom.Tokens.x)
        leaf.CreateHeightAttr(0.050)
        leaf.CreateRadiusAttr(0.0045)
        leaf.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.42, 0.04)])
        transform = UsdGeom.Xformable(leaf.GetPrim())
        transform.AddTranslateOp().Set(Gf.Vec3d(*translation))
        transform.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))

    root.GetPrim().SetCustomDataByKey("stageVlaAsset", "procedural_carrot")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(output)):
        raise OSError(f"Failed to export procedural carrot: {output}")
    return output


__all__ = ["build_carrot_asset"]
