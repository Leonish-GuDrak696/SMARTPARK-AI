"""Physical geometry for roundabout intersections and central obstacles."""

from dataclasses import dataclass
from math import cos, hypot, pi, sin
from typing import List, Tuple


Position = Tuple[float, float]


@dataclass(frozen=True)
class CircularObstacle:
    """A stationary circular obstacle in the simulation."""

    obstacle_id: str
    center: Position
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("Obstacle radius must be positive.")


@dataclass(frozen=True)
class RoundaboutGeometry:
    """Clockwise roundabout geometry using screen coordinates.

    Since screen y increases downwards, increasing angles travel clockwise.
    """

    intersection: Tuple[int, int]
    center: Position
    circulation_radius: float = 16.0
    statue_radius: float = 8.0

    def __post_init__(self):
        if self.circulation_radius <= 0:
            raise ValueError("Circulation radius must be positive.")
        if self.statue_radius <= 0:
            raise ValueError("Statue radius must be positive.")
        if self.statue_radius >= self.circulation_radius:
            raise ValueError(
                "Statue must be smaller than the circulation radius."
            )

    @property
    def statue(self) -> CircularObstacle:
        row, column = self.intersection
        return CircularObstacle(
            obstacle_id=f"STATUE_R{row}_C{column}",
            center=self.center,
            radius=self.statue_radius,
        )

    def point_at(self, angle: float) -> Position:
        """Return a point on the clockwise circulation centre-line."""
        return (
            self.center[0] + self.circulation_radius * cos(angle),
            self.center[1] + self.circulation_radius * sin(angle),
        )

    def clockwise_arc(
        self,
        start_angle: float,
        end_angle: float,
        segments: int = 8,
    ) -> List[Position]:
        """Generate points along the clockwise arc, excluding its start.

        Angles use screen coordinates: increasing angle is clockwise.
        The end angle is interpreted modulo one full revolution.
        """
        if segments < 1:
            raise ValueError("At least one arc segment is required.")

        raw_sweep = end_angle - start_angle
        sweep = raw_sweep % (2 * pi)

        # Preserve an explicitly requested complete revolution.
        if abs(raw_sweep) > 1e-12 and abs(sweep) < 1e-12:
            sweep = 2 * pi

        return [
            self.point_at(start_angle + sweep * index / segments)
            for index in range(1, segments + 1)
        ]
