"""Competition-style lunar resource recovery task definitions.

The competition field is one metre wide and 0.6 metres deep.  IsaacLab uses
``x`` as the forward direction from the Franka base and ``y`` as the lateral
direction, so the dimensions appear as ``(0.6, 1.0)`` in simulation code.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import hypot
import random


COMPETITION_FIELD_SIZE_M = (1.0, 0.6)
SIM_FIELD_SIZE_XY_M = (0.6, 1.0)
SIM_FIELD_CENTER_XY_M = (0.45, 0.0)
SIM_FIELD_X_BOUNDS_M = (0.15, 0.75)
SIM_FIELD_Y_BOUNDS_M = (-0.50, 0.50)

RECOVERY_ZONE_SIZE_M = (0.20, 0.20)
RECOVERY_ZONE_CENTER_XY_M = (0.28, -0.38)
RECOVERY_ZONE_HALF_EXTENTS_XY_M = (0.10, 0.10)
RECOVERY_SLOT_OFFSETS_XY_M = (
    (-0.055, -0.055),
    (0.000, -0.055),
    (0.055, -0.055),
    (-0.030, 0.025),
    (0.030, 0.025),
)

RESOURCE_SCENE_NAMES = ("cube_1", "cube_2", "cube_3", "cube_4", "cube_5")
RESOURCE_COLORS = ("blue", "yellow", "blue", "yellow", "blue")
RESOURCE_LABELS = tuple(
    f"{color}_resource_{index}"
    for index, color in enumerate(RESOURCE_COLORS, start=1)
)
RESOURCE_SIZE_XYZ_M = (0.04, 0.04, 0.04)
RESOURCE_MIN_SEPARATION_M = 0.09

BASIC_RESOURCE_POSITIONS_XY_M = (
    (0.32, -0.12),
    (0.46, -0.18),
    (0.60, -0.10),
    (0.38, 0.12),
    (0.58, 0.18),
)


@dataclass(frozen=True)
class LunarRoundSpec:
    name: str
    instruction: str
    required_resources: int
    localization_points_per_resource: int = 5
    recovery_points_per_resource: int = 5
    startup_points: int = 10
    require_two_colors: bool = True

    @property
    def maximum_runtime_score(self) -> int:
        return self.startup_points + self.required_resources * (
            self.localization_points_per_resource
            + self.recovery_points_per_resource
        )


LUNAR_ROUNDS = {
    "basic": LunarRoundSpec(
        name="basic",
        instruction=(
            "定位至少3个资源点，并将包含蓝色和黄色的3个资源点抓取后放入红色回收区"
        ),
        required_resources=3,
    ),
    "challenge": LunarRoundSpec(
        name="challenge",
        instruction=(
            "定位全部5个资源点，并将3个蓝色和2个黄色资源点全部抓取后放入红色回收区"
        ),
        required_resources=5,
    ),
}


def get_lunar_round(name: str) -> LunarRoundSpec:
    key = str(name).strip().lower()
    try:
        return LUNAR_ROUNDS[key]
    except KeyError as error:
        choices = ", ".join(LUNAR_ROUNDS)
        raise ValueError(f"Unknown lunar round {name!r}. Available: {choices}") from error


def _inside_recovery_zone_xy(position_xy, *, margin_m=0.0) -> bool:
    return all(
        abs(float(value) - center) <= half_extent - float(margin_m)
        for value, center, half_extent in zip(
            position_xy,
            RECOVERY_ZONE_CENTER_XY_M,
            RECOVERY_ZONE_HALF_EXTENTS_XY_M,
        )
    )


def _inside_field_xy(position_xy, *, margin_m=0.0) -> bool:
    x, y = (float(value) for value in position_xy)
    return (
        SIM_FIELD_X_BOUNDS_M[0] + margin_m
        <= x
        <= SIM_FIELD_X_BOUNDS_M[1] - margin_m
        and SIM_FIELD_Y_BOUNDS_M[0] + margin_m
        <= y
        <= SIM_FIELD_Y_BOUNDS_M[1] - margin_m
    )


def generate_resource_positions(round_name: str, seed: int) -> tuple[tuple[float, float], ...]:
    """Return the team layout for basic or a referee-randomized challenge layout."""

    spec = get_lunar_round(round_name)
    if spec.name == "basic":
        return BASIC_RESOURCE_POSITIONS_XY_M

    generator = random.Random(int(seed))
    positions: list[tuple[float, float]] = []
    # Keep the randomized challenge layout inside the reliable Franka workspace.
    x_bounds = (0.30, 0.66)
    y_bounds = (-0.22, 0.30)
    for _ in range(10_000):
        candidate = (
            generator.uniform(*x_bounds),
            generator.uniform(*y_bounds),
        )
        if _inside_recovery_zone_xy(candidate, margin_m=RESOURCE_SIZE_XYZ_M[0] / 2.0):
            continue
        if any(
            hypot(candidate[0] - other[0], candidate[1] - other[1])
            < RESOURCE_MIN_SEPARATION_M
            for other in positions
        ):
            continue
        positions.append(candidate)
        if len(positions) == len(RESOURCE_SCENE_NAMES):
            return tuple(positions)
    raise RuntimeError("Could not generate five separated challenge resource positions")


def plan_resource_order(
    round_name: str,
    positions_xy,
) -> tuple[int, ...]:
    """Choose resources and order them by estimated base-pick-zone travel."""

    spec = get_lunar_round(round_name)
    positions = tuple(tuple(float(value) for value in item[:2]) for item in positions_xy)
    if len(positions) != len(RESOURCE_SCENE_NAMES):
        raise ValueError("Exactly five resource positions are required")

    def trip_cost(index: int) -> float:
        x, y = positions[index]
        to_pick = hypot(x, y)
        to_zone = hypot(
            x - RECOVERY_ZONE_CENTER_XY_M[0],
            y - RECOVERY_ZONE_CENTER_XY_M[1],
        )
        return to_pick + to_zone

    if spec.required_resources == len(positions):
        selected = tuple(range(len(positions)))
    else:
        candidates = (
            group
            for group in combinations(range(len(positions)), spec.required_resources)
            if not spec.require_two_colors
            or len({RESOURCE_COLORS[index] for index in group}) >= 2
        )
        selected = min(candidates, key=lambda group: sum(trip_cost(i) for i in group))
    return tuple(sorted(selected, key=trip_cost))


def resource_inside_recovery_zone(
    object_position_xyz,
    zone_position_xyz,
    *,
    tolerance_m=0.005,
) -> bool:
    """Strictly require the complete 4 cm resource cube to lie inside the zone."""

    object_position = tuple(float(value) for value in object_position_xyz)
    zone_position = tuple(float(value) for value in zone_position_xyz)
    half_object = RESOURCE_SIZE_XYZ_M[0] / 2.0
    inside_xy = all(
        abs(object_position[axis] - zone_position[axis]) + half_object
        <= RECOVERY_ZONE_HALF_EXTENTS_XY_M[axis] + tolerance_m
        for axis in (0, 1)
    )
    relative_height = object_position[2] - zone_position[2]
    return inside_xy and -tolerance_m <= relative_height <= 0.06


def score_lunar_round(
    round_name: str,
    *,
    startup_succeeded: bool,
    localized_count: int,
    recovered_indices,
) -> dict:
    """Score executable items from the guide; the separately judged document is omitted."""

    spec = get_lunar_round(round_name)
    recovered = tuple(int(index) for index in recovered_indices)
    recovered_colors = {RESOURCE_COLORS[index] for index in recovered}
    color_requirement_met = (
        not spec.require_two_colors or len(recovered_colors) >= 2
    )
    scored_localizations = min(max(int(localized_count), 0), spec.required_resources)
    scored_recoveries = min(len(set(recovered)), spec.required_resources)
    startup_score = spec.startup_points if startup_succeeded else 0
    localization_score = (
        scored_localizations * spec.localization_points_per_resource
    )
    recovery_score = scored_recoveries * spec.recovery_points_per_resource
    return {
        "startup": startup_score,
        "localization": localization_score,
        "recovery": recovery_score,
        "total": startup_score + localization_score + recovery_score,
        "maximum": spec.maximum_runtime_score,
        "color_requirement_met": color_requirement_met,
        "round_completed": (
            startup_succeeded
            and scored_localizations >= spec.required_resources
            and scored_recoveries >= spec.required_resources
            and color_requirement_met
        ),
        "technical_document_points_included": False,
    }


__all__ = [
    "BASIC_RESOURCE_POSITIONS_XY_M",
    "COMPETITION_FIELD_SIZE_M",
    "LUNAR_ROUNDS",
    "LunarRoundSpec",
    "RECOVERY_SLOT_OFFSETS_XY_M",
    "RECOVERY_ZONE_CENTER_XY_M",
    "RECOVERY_ZONE_HALF_EXTENTS_XY_M",
    "RECOVERY_ZONE_SIZE_M",
    "RESOURCE_COLORS",
    "RESOURCE_LABELS",
    "RESOURCE_SCENE_NAMES",
    "RESOURCE_SIZE_XYZ_M",
    "SIM_FIELD_CENTER_XY_M",
    "SIM_FIELD_SIZE_XY_M",
    "generate_resource_positions",
    "get_lunar_round",
    "plan_resource_order",
    "resource_inside_recovery_zone",
    "score_lunar_round",
]
