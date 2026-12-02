"""Geometric collision detection for autonomous vehicles."""

from math import hypot
from typing import Iterable, Tuple

from environment.vehicle import Vehicle


Position = Tuple[float, float]


def distance_between(
    first: Position,
    second: Position,
) -> float:
    return hypot(
        first[0] - second[0],
        first[1] - second[1],
    )


def circles_overlap(
    first_position: Position,
    first_radius: float,
    second_position: Position,
    second_radius: float,
) -> bool:
    if first_radius < 0 or second_radius < 0:
        raise ValueError("Circle radii cannot be negative.")

    return distance_between(
        first_position,
        second_position,
    ) < first_radius + second_radius


def vehicles_collide(first: Vehicle, second: Vehicle) -> bool:
    if first.vehicle_id == second.vehicle_id:
        return False

    return circles_overlap(
        first.position,
        first.radius,
        second.position,
        second.radius,
    )


def movement_is_safe(
    vehicle: Vehicle,
    proposed_position: Position,
    other_vehicles: Iterable[Vehicle],
) -> bool:
    """Check whether a proposed vehicle position overlaps another car."""

    for other in other_vehicles:
        if other.vehicle_id == vehicle.vehicle_id:
            continue

        if circles_overlap(
            proposed_position,
            vehicle.radius,
            other.position,
            other.radius,
        ):
            return False

    return True

def trajectories_are_safe(
    first_start,
    first_end,
    first_radius,
    second_start,
    second_end,
    second_radius,
):
    """Check minimum separation between two vehicles during one tick."""
    if first_radius < 0 or second_radius < 0:
        raise ValueError("Vehicle radii cannot be negative.")

    # Relative movement of the two vehicles.
    rx = first_start[0] - second_start[0]
    ry = first_start[1] - second_start[1]

    vx = (
        (first_end[0] - first_start[0])
        - (second_end[0] - second_start[0])
    )
    vy = (
        (first_end[1] - first_start[1])
        - (second_end[1] - second_start[1])
    )

    velocity_squared = vx * vx + vy * vy

    if velocity_squared == 0:
        t = 0.0
    else:
        t = max(
            0.0,
            min(
                1.0,
                -(rx * vx + ry * vy) / velocity_squared,
            ),
        )

    closest_x = rx + t * vx
    closest_y = ry + t * vy
    minimum_distance = hypot(closest_x, closest_y)

    # Tangency is allowed; actual overlap is not.
    return minimum_distance + 1e-9 >= first_radius + second_radius



def trajectory_avoids_obstacle(
    vehicle_start: Position,
    vehicle_end: Position,
    vehicle_radius: float,
    obstacle_center: Position,
    obstacle_radius: float,
) -> bool:
    """Check a complete straight movement segment against a circular obstacle.

    Tangency is allowed; actual overlap is rejected.
    """
    if vehicle_radius < 0 or obstacle_radius < 0:
        raise ValueError("Collision radii cannot be negative.")

    dx = vehicle_end[0] - vehicle_start[0]
    dy = vehicle_end[1] - vehicle_start[1]
    length_squared = dx * dx + dy * dy

    if length_squared <= 1e-12:
        closest_x, closest_y = vehicle_start
    else:
        projection = (
            (obstacle_center[0] - vehicle_start[0]) * dx
            + (obstacle_center[1] - vehicle_start[1]) * dy
        ) / length_squared

        t = max(0.0, min(1.0, projection))
        closest_x = vehicle_start[0] + t * dx
        closest_y = vehicle_start[1] + t * dy

    minimum_distance = hypot(
        closest_x - obstacle_center[0],
        closest_y - obstacle_center[1],
    )

    return (
        minimum_distance + 1e-9
        >= vehicle_radius + obstacle_radius
    )
