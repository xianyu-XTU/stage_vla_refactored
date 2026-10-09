"""Local YCB asset registry.

This module only describes files.  It deliberately does not import Isaac Lab,
so task configuration, tests, and data tools can inspect the asset library
without starting the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_ROOT = PROJECT_ROOT / "assets"
_YCB_VISUAL_ROOT = Path("Isaac/Props/YCB/Axis_Aligned")
_YCB_PHYSICS_ROOT = Path("Isaac/Props/YCB/Axis_Aligned_Physics")
_YCB_GENERATED_PHYSICS_ROOT = Path(
    "Isaac/Props/YCB/Generated_Physics"
)


@dataclass(frozen=True)
class YCBAsset:
    """Paths and simulation capability for one YCB object."""

    name: str
    visual_reference: Path
    physics_reference: Path | None = None
    size_xyz_m: tuple[float, float, float] | None = None
    mass_kg: float | None = None
    upright_rotation_xyzw: tuple[float, float, float, float] = (
        0.7071067811865476,
        0.0,
        0.0,
        0.7071067811865476,
    )
    local_up_axis: str = "y"
    grasp_height_ratio: float = 0.5
    transport_translation_limit_m: float = 0.0075
    carry_leveling_max_angle_rad: float = 0.02
    placement_align_height_tolerance_m: float = 0.015
    placement_release_height_m: float | None = None
    transport_clearance_m: float = 0.015
    lift_height_m: float = 0.060
    grasp_width_m: float | None = None
    max_compression_m: float = 0.018
    release_xy_tolerance_m: float = 0.008
    center_of_mass_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    collision_approximation: str | None = None
    generated_physics: bool = False
    stackable: bool = True
    procedural_kind: str | None = None

    @property
    def label(self) -> str:
        prefix, separator, label = self.name.partition("_")
        return label if separator and prefix.isdigit() else self.name

    @property
    def physics_ready(self) -> bool:
        return self.physics_reference is not None

    @property
    def capability(self) -> str:
        return "physics_ready" if self.physics_ready else "visual_only"

    def require_physical_profile(self) -> None:
        if not self.physics_ready:
            raise ValueError(f"YCB object {self.name!r} is visual-only")
        if self.size_xyz_m is None or self.mass_kg is None:
            raise ValueError(f"YCB object {self.name!r} has no physical profile")
        if self.grasp_width_m is None:
            raise ValueError(f"YCB object {self.name!r} has no grasp width")

    def visual_path(self, asset_root: str | Path | None = None) -> Path:
        root = DEFAULT_ASSET_ROOT if asset_root is None else Path(asset_root)
        return root.expanduser().resolve() / self.visual_reference

    def physics_path(self, asset_root: str | Path | None = None) -> Path:
        if self.physics_reference is None:
            raise ValueError(
                f"YCB object {self.name!r} has no audited physics USD; "
                "use it for rendering only"
            )
        root = DEFAULT_ASSET_ROOT if asset_root is None else Path(asset_root)
        return root.expanduser().resolve() / self.physics_reference

    def simulation_path(
        self,
        asset_root: str | Path | None = None,
        *,
        require_physics: bool = True,
    ) -> Path:
        """Return the correct USD and fail early for unsupported physics use."""

        path = (
            self.physics_path(asset_root)
            if require_physics
            else self.visual_path(asset_root)
        )
        if not path.is_file():
            raise FileNotFoundError(f"YCB USD is missing: {path}")
        return path


_YCB_NAMES = (
    "002_master_chef_can",
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "007_tuna_fish_can",
    "008_pudding_box",
    "009_gelatin_box",
    "010_potted_meat_can",
    "011_banana",
    "019_pitcher_base",
    "021_bleach_cleanser",
    "024_bowl",
    "025_mug",
    "035_power_drill",
    "036_wood_block",
    "037_scissors",
    "040_large_marker",
    "051_large_clamp",
    "052_extra_large_clamp",
    "061_foam_brick",
)

_PHYSICAL_PROFILES = {
    "003_cracker_box": {
        "size_xyz_m": (0.164036, 0.071800, 0.213437),
        "mass_kg": 0.411,
        "grasp_width_m": 0.071800,
        "grasp_height_ratio": 0.8,
        "max_compression_m": 0.018,
    },
    "004_sugar_box": {
        "size_xyz_m": (0.092677, 0.045134, 0.176253),
        "mass_kg": 0.514,
        "grasp_width_m": 0.045134,
        "grasp_height_ratio": 0.7,
        "max_compression_m": 0.018,
        "transport_translation_limit_m": 0.005,
        "carry_leveling_max_angle_rad": 0.0,
        "placement_align_height_tolerance_m": 0.025,
        "placement_release_height_m": 0.195,
    },
    "005_tomato_soup_can": {
        "size_xyz_m": (0.067659, 0.067714, 0.101855),
        "mass_kg": 0.349,
        "grasp_width_m": 0.067659,
        "transport_translation_limit_m": 0.005,
        "max_compression_m": 0.018,
    },
    "006_mustard_bottle": {
        "size_xyz_m": (0.096024, 0.058249, 0.191301),
        "mass_kg": 0.603,
        "upright_rotation_xyzw": (
            -0.7071067811865476,
            0.0,
            0.0,
            0.7071067811865476,
        ),
        "local_up_axis": "-y",
        "grasp_width_m": 0.058249,
        "grasp_height_ratio": 0.8,
        "lift_height_m": 0.040,
        "max_compression_m": 0.024,
    },
    "011_banana": {
        "size_xyz_m": (0.197174, 0.074066, 0.038649),
        "mass_kg": 0.066,
        "grasp_width_m": 0.040,
        "max_compression_m": 0.010,
        "center_of_mass_xyz_m": (0.000734, -0.000016, -0.009111),
        "collision_approximation": "convexDecomposition",
        "generated_physics": True,
        "transport_translation_limit_m": 0.005,
        "lift_height_m": 0.050,
        "release_xy_tolerance_m": 0.015,
    },
    "051_large_clamp": {
        "size_xyz_m": (0.164941, 0.036413, 0.121666),
        "mass_kg": 0.125,
        "grasp_width_m": 0.036,
        "grasp_height_ratio": 0.70,
        "max_compression_m": 0.010,
        "center_of_mass_xyz_m": (-0.009639, -0.000720, -0.000021),
        "collision_approximation": "convexDecomposition",
        "generated_physics": True,
        "transport_translation_limit_m": 0.005,
        "lift_height_m": 0.050,
        "release_xy_tolerance_m": 0.015,
        "stackable": False,
    },
}


def _make_asset(name: str) -> YCBAsset:
    physics_reference = None
    profile = _PHYSICAL_PROFILES.get(name, {})
    if profile:
        physics_root = (
            _YCB_GENERATED_PHYSICS_ROOT
            if profile.get("generated_physics")
            else _YCB_PHYSICS_ROOT
        )
        physics_reference = physics_root / f"{name}.usd"
    return YCBAsset(
        name=name,
        visual_reference=_YCB_VISUAL_ROOT / f"{name}.usd",
        physics_reference=physics_reference,
        **profile,
    )


YCB_ASSETS = {name: _make_asset(name) for name in _YCB_NAMES}

PROCEDURAL_ASSETS = {
    "carrot": YCBAsset(
        name="carrot",
        visual_reference=Path("Procedural/carrot.usd"),
        physics_reference=Path("Procedural/carrot.usd"),
        size_xyz_m=(0.210, 0.052, 0.052),
        mass_kg=0.080,
        upright_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
        local_up_axis="z",
        grasp_width_m=0.046,
        max_compression_m=0.012,
        transport_translation_limit_m=0.005,
        transport_clearance_m=0.070,
        lift_height_m=0.050,
        stackable=False,
        procedural_kind="carrot",
    ),
}


def get_ycb_asset(name: str) -> YCBAsset:
    """Look up an object by its canonical YCB name."""

    try:
        return YCB_ASSETS[name]
    except KeyError as exc:
        choices = ", ".join(YCB_ASSETS)
        raise KeyError(f"Unknown YCB object {name!r}. Available: {choices}") from exc


def get_physics_ycb_asset(name: str) -> YCBAsset:
    """Resolve a canonical name or short semantic label for simulation."""

    canonical = str(name).strip().lower()
    assets = {**YCB_ASSETS, **PROCEDURAL_ASSETS}
    asset = assets.get(canonical)
    if asset is None:
        matches = [item for item in assets.values() if item.label == canonical]
        if len(matches) != 1:
            choices = ", ".join(
                item.label for item in assets.values() if item.physics_ready
            )
            raise KeyError(
                f"Unknown physics-ready YCB object {name!r}. Available: {choices}"
            )
        asset = matches[0]
    asset.require_physical_profile()
    return asset


def list_ycb_assets(*, physics_ready: bool | None = None) -> tuple[YCBAsset, ...]:
    assets = tuple(YCB_ASSETS.values())
    if physics_ready is None:
        return assets
    return tuple(asset for asset in assets if asset.physics_ready is physics_ready)


__all__ = [
    "DEFAULT_ASSET_ROOT",
    "YCBAsset",
    "YCB_ASSETS",
    "PROCEDURAL_ASSETS",
    "get_ycb_asset",
    "get_physics_ycb_asset",
    "list_ycb_assets",
]
