import pytest

from environment.terrain import (
    TERRAIN_COLLISION_PENALTY,
    TerrainMap,
    TerrainRegion,
    generate_terrain,
)


def square():
    return TerrainRegion(
        "lake", "water",
        ((40, 40), (60, 40), (60, 60), (40, 60)),
    )


def test_region_contains_interior_and_boundary():
    region = square()
    assert region.contains((50, 50))
    assert region.contains((40, 50))
    assert not region.contains((20, 50))


def test_segment_crossing_terrain_is_blocked():
    terrain = TerrainMap(100, 100, (square(),))
    assert not terrain.segment_is_clear((10, 50), (90, 50))


def test_segment_near_terrain_respects_vehicle_clearance():
    terrain = TerrainMap(100, 100, (square(),))
    assert terrain.segment_is_clear((10, 35), (90, 35), clearance=2)
    assert not terrain.segment_is_clear((10, 42), (90, 42), clearance=3)


def test_segment_outside_city_boundary_is_blocked():
    terrain = TerrainMap(100, 100)
    assert not terrain.segment_is_clear((10, 10), (110, 10))
    assert terrain.segment_is_clear((10, 10), (90, 90))


def test_collision_penalty_is_severe_only_inside_restricted_area():
    terrain = TerrainMap(100, 100, (square(),))
    assert terrain.collision_penalty((50, 50)) == TERRAIN_COLLISION_PENALTY
    assert terrain.collision_penalty((20, 20)) == 0
    assert terrain.collision_penalty((-1, 20)) == TERRAIN_COLLISION_PENALTY


def test_procedural_terrain_is_reproducible_and_irregular():
    first = generate_terrain(640, 640, seed=43, region_count=5)
    second = generate_terrain(640, 640, seed=43, region_count=5)
    different = generate_terrain(640, 640, seed=44, region_count=5)

    assert first == second
    assert len(first.regions) == 5
    assert first != different
    assert all(len(region.vertices) >= 7 for region in first.regions)


def test_invalid_terrain_inputs_are_rejected():
    with pytest.raises(ValueError):
        generate_terrain(100, 100, seed=1, region_count=-1)
    with pytest.raises(ValueError):
        TerrainRegion("bad", "lava", ((0, 0), (1, 0), (0, 1)))
