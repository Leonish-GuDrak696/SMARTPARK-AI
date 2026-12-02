"""Procedural, non-traversable terrain for SMARTPARK-AI.

Pure-Python geometry. Terrain is independent of road topology so the city
generator, navigation planner and collision system can share one authority.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, TypeAlias

Point: TypeAlias = tuple[float, float]

TERRAIN_COLLISION_PENALTY = -1000.0


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq))
    projection = (a[0] + t * dx, a[1] + t * dy)
    return math.dist(p, projection)


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    eps = 1e-9
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)

    if ((ab_c > eps and ab_d < -eps) or (ab_c < -eps and ab_d > eps)) and (
        (cd_a > eps and cd_b < -eps) or (cd_a < -eps and cd_b > eps)
    ):
        return True

    def on_segment(p: Point, q: Point, r: Point) -> bool:
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
            and abs(_cross(p, r, q)) <= eps
        )

    return (
        (abs(ab_c) <= eps and on_segment(a, c, b))
        or (abs(ab_d) <= eps and on_segment(a, d, b))
        or (abs(cd_a) <= eps and on_segment(c, a, d))
        or (abs(cd_b) <= eps and on_segment(c, b, d))
    )


@dataclass(frozen=True)
class TerrainRegion:
    region_id: str
    terrain_type: str
    vertices: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.vertices) < 3:
            raise ValueError("A terrain region needs at least three vertices.")
        if self.terrain_type not in {"water", "forest", "mountain", "restricted"}:
            raise ValueError(f"Unsupported terrain type: {self.terrain_type}")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.vertices]
        ys = [p[1] for p in self.vertices]
        return min(xs), min(ys), max(xs), max(ys)

    def contains(self, point: Point) -> bool:
        x, y = point
        inside = False
        vertices = self.vertices
        for i, a in enumerate(vertices):
            b = vertices[(i + 1) % len(vertices)]
            if _point_segment_distance(point, a, b) <= 1e-9:
                return True
            if (a[1] > y) != (b[1] > y):
                crossing_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                if x < crossing_x:
                    inside = not inside
        return inside

    def intersects_segment(self, start: Point, end: Point, clearance: float = 0.0) -> bool:
        if clearance < 0:
            raise ValueError("clearance cannot be negative")

        min_x, min_y, max_x, max_y = self.bounds
        if (
            max(start[0], end[0]) + clearance < min_x
            or min(start[0], end[0]) - clearance > max_x
            or max(start[1], end[1]) + clearance < min_y
            or min(start[1], end[1]) - clearance > max_y
        ):
            return False

        if self.contains(start) or self.contains(end):
            return True

        for i, a in enumerate(self.vertices):
            b = self.vertices[(i + 1) % len(self.vertices)]
            if _segments_intersect(start, end, a, b):
                return True
            if clearance and min(
                _point_segment_distance(start, a, b),
                _point_segment_distance(end, a, b),
                _point_segment_distance(a, start, end),
                _point_segment_distance(b, start, end),
            ) <= clearance:
                return True
        return False


@dataclass(frozen=True)
class TerrainMap:
    width: float
    height: float
    regions: tuple[TerrainRegion, ...] = ()
    origin_x: float = 0.0
    origin_y: float = 0.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Terrain map dimensions must be positive.")

    def is_inside(self, point: Point) -> bool:
        return (
            self.origin_x <= point[0] <= self.origin_x + self.width
            and self.origin_y <= point[1] <= self.origin_y + self.height
        )

    def region_at(self, point: Point) -> TerrainRegion | None:
        return next((r for r in self.regions if r.contains(point)), None)

    def is_restricted(self, point: Point) -> bool:
        return not self.is_inside(point) or self.region_at(point) is not None

    def segment_is_clear(self, start: Point, end: Point, clearance: float = 0.0) -> bool:
        if not self.is_inside(start) or not self.is_inside(end):
            return False
        return not any(r.intersects_segment(start, end, clearance) for r in self.regions)

    def collision_penalty(self, point: Point) -> float:
        return TERRAIN_COLLISION_PENALTY if self.is_restricted(point) else 0.0


def _make_irregular_polygon(
    rng: random.Random, center: Point, radius_x: float, radius_y: float, sides: int
) -> tuple[Point, ...]:
    rotation = rng.uniform(0, math.tau)
    vertices = []
    for i in range(sides):
        angle = rotation + math.tau * i / sides
        scale = rng.uniform(0.72, 1.18)
        vertices.append((
            center[0] + math.cos(angle) * radius_x * scale,
            center[1] + math.sin(angle) * radius_y * scale,
        ))
    return tuple(vertices)


def generate_terrain(
    width: float,
    height: float,
    seed: int,
    region_count: int = 5,
    margin: float = 30.0,
) -> TerrainMap:
    """Generate reproducible irregular restricted regions within a city territory.

    The generator intentionally does not generate roads. The road generator
    must route around these regions and validate access to every parking area.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Map dimensions must be positive.")
    if region_count < 0:
        raise ValueError("region_count cannot be negative")
    if margin < 0 or width <= 2 * margin or height <= 2 * margin:
        raise ValueError("Map is too small for the requested terrain margin.")

    rng = random.Random(seed)
    kinds = ("water", "forest", "mountain", "restricted")
    regions: list[TerrainRegion] = []
    occupied_boxes: list[tuple[float, float, float, float]] = []
    min_dimension = min(width, height)

    for index in range(region_count):
        for _attempt in range(100):
            rx = rng.uniform(min_dimension * 0.045, min_dimension * 0.105)
            ry = rng.uniform(min_dimension * 0.045, min_dimension * 0.105)
            cx = rng.uniform(margin + rx, width - margin - rx)
            cy = rng.uniform(margin + ry, height - margin - ry)
            vertices = _make_irregular_polygon(rng, (cx, cy), rx, ry, rng.randint(7, 11))
            region = TerrainRegion(f"terrain-{index:02d}", rng.choice(kinds), vertices)
            x1, y1, x2, y2 = region.bounds
            padded = (x1 - 18, y1 - 18, x2 + 18, y2 + 18)

            overlaps = any(
                not (padded[2] < b[0] or padded[0] > b[2] or
                     padded[3] < b[1] or padded[1] > b[3])
                for b in occupied_boxes
            )
            if not overlaps:
                regions.append(region)
                occupied_boxes.append(padded)
                break

    return TerrainMap(width, height, tuple(regions))



def generate_block_terrain(grid, seed: int, region_count: int = 5) -> TerrainMap:
    """Place irregular terrain inside city blocks, away from existing roads.

    This keeps the current grid usable as a baseline while giving it genuine
    non-traversable land regions. The future procedural road generator can
    use the same TerrainMap to route roads around these regions.
    """
    if region_count < 0:
        raise ValueError("region_count cannot be negative")

    intersections = list(grid.intersections.values())
    xs = sorted({float(point[0]) for point in intersections})
    ys = sorted({float(point[1]) for point in intersections})

    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("Grid needs at least two rows and columns.")

    cells = [
        ((x1 + x2) / 2, (y1 + y2) / 2, min(x2 - x1, y2 - y1))
        for x1, x2 in zip(xs, xs[1:])
        for y1, y2 in zip(ys, ys[1:])
    ]

    rng = random.Random(seed)
    rng.shuffle(cells)
    regions = []

    for index, (cx, cy, spacing) in enumerate(cells[:region_count]):
        # Keep regions inside blocks with generous clearance from road edges.
        radius = spacing * rng.uniform(0.105, 0.135)
        vertices = _make_irregular_polygon(
            rng,
            (cx, cy),
            radius * rng.uniform(0.85, 1.15),
            radius * rng.uniform(0.85, 1.15),
            rng.randint(7, 10),
        )
        regions.append(
            TerrainRegion(
                f"terrain-{index:02d}",
                rng.choice(("water", "forest", "mountain", "restricted")),
                vertices,
            )
        )

    width = max(xs) - min(0.0, min(xs)) if min(xs) >= 0 else max(xs) - min(xs)
    height = max(ys) - min(0.0, min(ys)) if min(ys) >= 0 else max(ys) - min(ys)

    # The legacy grid's perimeter lanes can extend slightly beyond its nodes.
    return TerrainMap(max(width, 1.0), max(height, 1.0), tuple(regions))
