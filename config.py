"""Central configuration for SMARTPARK-AI."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    """The three primary user-adjustable simulation parameters."""

    parking_area_count: int = 3
    slots_per_area: int = 5
    autonomous_vehicle_count: int = 10

    # Internal environment settings; not additional user controls.
    random_seed: int = 42
    grid_rows: int = 5
    grid_columns: int = 5
    road_spacing: float = 160.0
    slot_spacing: float = 12.0
    parking_offset: float = 28.0

    def validate(self) -> None:
        if self.parking_area_count < 1:
            raise ValueError("At least one parking area is required.")

        if self.slots_per_area < 5:
            raise ValueError("Every parking area must have at least 5 slots.")

        if self.autonomous_vehicle_count < 0:
            raise ValueError("Vehicle count cannot be negative.")

        if self.grid_rows < 2 or self.grid_columns < 2:
            raise ValueError("The road grid must have at least 2 rows and columns.")

        if self.road_spacing <= 0 or self.slot_spacing <= 0:
            raise ValueError("Road and slot spacing must be positive.")

        if self.parking_offset <= 0:
            raise ValueError("Parking offset must be positive.")

        available_road_sections = (
            self.grid_rows * (self.grid_columns - 1)
            + self.grid_columns * (self.grid_rows - 1)
        )

        if self.parking_area_count > available_road_sections:
            raise ValueError(
                f"Requested {self.parking_area_count} parking areas, "
                f"but the city has only {available_road_sections} road sections."
            )


def create_config(
    parking_area_count: int = 3,
    slots_per_area: int = 5,
    autonomous_vehicle_count: int = 10,
) -> SimulationConfig:
    """Create and validate a simulation configuration."""

    config = SimulationConfig(
        parking_area_count=parking_area_count,
        slots_per_area=slots_per_area,
        autonomous_vehicle_count=autonomous_vehicle_count,
    )
    config.validate()
    return config


# Default configuration used when running main.py.
CONFIG = create_config()