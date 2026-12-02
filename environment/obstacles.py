"""Static obstacle representation for future navigation experiments."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Obstacle:
    obstacle_id: str
    position: Tuple[float, float]
    radius: float = 5.0

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("Obstacle radius must be positive.")