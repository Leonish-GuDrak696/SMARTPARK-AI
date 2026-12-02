"""Parking-lot geometry and slot allocation for network-backed scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from shapely.geometry import Point, Polygon

from environment.city_scenario import ScenarioParkingLot
from environment.parking_slot import ParkingSlot, SlotStatus


@dataclass
class NetworkParkingLot:
    lot_id: str
    center: tuple[float, float]
    footprint: tuple[tuple[float, float], ...]
    access_node: str
    access_point: tuple[float, float]
    road_access_point: tuple[float, float]
    driveway: tuple[tuple[float, float], ...]
    driveway_width: float
    entry_road_ids: tuple[str, ...]
    exit_road_ids: tuple[str, ...]
    slots: tuple[ParkingSlot, ...]

    @property
    def capacity(self) -> int:
        return len(self.slots)

    @property
    def available_slots(self) -> int:
        return sum(slot.status == SlotStatus.AVAILABLE for slot in self.slots)

    @property
    def reserved_slots(self) -> int:
        return sum(slot.status == SlotStatus.RESERVED for slot in self.slots)

    @property
    def occupied_slots(self) -> int:
        return sum(slot.status == SlotStatus.OCCUPIED for slot in self.slots)

    @property
    def geometry(self) -> Polygon:
        return Polygon(self.footprint)

    @classmethod
    def from_scenario(
        cls,
        source: ScenarioParkingLot,
        boundary_margin: float = 2.0,
    ) -> "NetworkParkingLot":
        if boundary_margin < 0:
            raise ValueError("boundary_margin cannot be negative")

        footprint = Polygon(source.footprint)
        if not footprint.is_valid or footprint.area <= 0:
            raise ValueError(f"Invalid footprint for lot {source.lot_id}")

        capacity = source.capacity
        if capacity < 1 or capacity % 4:
            raise ValueError(
                f"Lot {source.lot_id} capacity must be a positive multiple of 4"
            )

        rectangle = footprint.minimum_rotated_rectangle
        corners = list(rectangle.exterior.coords)[:-1]

        if len(corners) != 4:
            raise ValueError(
                f"Lot {source.lot_id} does not have rectangular geometry"
            )

        edges = []
        for index in range(4):
            first = corners[index]
            second = corners[(index + 1) % 4]
            length = hypot(second[0] - first[0], second[1] - first[1])
            edges.append((length, first, second))

        long_edge = max(edges, key=lambda item: item[0])
        short_edge = min(edges, key=lambda item: item[0])

        long_length = long_edge[0]
        short_length = short_edge[0]

        if long_length <= 2 * boundary_margin:
            raise ValueError(f"Lot {source.lot_id} is too short for slot margins")
        if short_length <= 2 * boundary_margin:
            raise ValueError(f"Lot {source.lot_id} is too narrow for slot margins")

        ux = (long_edge[2][0] - long_edge[1][0]) / long_length
        uy = (long_edge[2][1] - long_edge[1][1]) / long_length

        vx = (short_edge[2][0] - short_edge[1][0]) / short_length
        vy = (short_edge[2][1] - short_edge[1][1]) / short_length

        # Derive the lower bounds from every corner. The selected edge
        # directions are not guaranteed to point toward increasing
        # coordinates from corners[0].
        origin_projection_u = min(
            x * ux + y * uy for x, y in corners
        )
        origin_projection_v = min(
            x * vx + y * vy for x, y in corners
        )

        # Four columns along the longer dimension. The number of rows
        # follows directly from the scenario's configured capacity.
        columns = 4
        rows = capacity // columns

        usable_u = long_length - 2 * boundary_margin
        usable_v = short_length - 2 * boundary_margin

        slots = []
        for row in range(rows):
            for column in range(columns):
                u = (
                    origin_projection_u
                    + boundary_margin
                    + (column + 0.5) * usable_u / columns
                )
                v = (
                    origin_projection_v
                    + boundary_margin
                    + (row + 0.5) * usable_v / rows
                )

                position = (
                    u * ux + v * vx,
                    u * uy + v * vy,
                )

                if not footprint.contains(Point(position)):
                    raise ValueError(
                        f"Generated slot lies outside lot {source.lot_id}: "
                        f"{position}"
                    )

                slots.append(ParkingSlot(
                    slot_id=f"{source.lot_id}_slot_{len(slots) + 1:02d}",
                    position=position,
                ))

        return cls(
            lot_id=source.lot_id,
            center=source.center,
            footprint=source.footprint,
            access_node=source.access_node,
            access_point=source.access_point,
            road_access_point=source.road_access_point,
            driveway=source.driveway,
            driveway_width=source.driveway_width,
            entry_road_ids=source.entry_road_ids,
            exit_road_ids=source.exit_road_ids,
            slots=tuple(slots),
        )

    def get_slot(self, slot_id: str) -> ParkingSlot:
        for slot in self.slots:
            if slot.slot_id == slot_id:
                return slot
        raise KeyError(f"Unknown slot {slot_id} in lot {self.lot_id}")

    def find_available_slot(self) -> ParkingSlot | None:
        return next(
            (slot for slot in self.slots if slot.is_available),
            None,
        )

    def reserve_slot(self, vehicle_id: str) -> ParkingSlot | None:
        """Atomically reserve the next available slot for one vehicle."""
        if not vehicle_id:
            raise ValueError("vehicle_id cannot be empty")

        for slot in self.slots:
            if slot.reserve(vehicle_id):
                return slot

        return None

    def release_vehicle(self, vehicle_id: str) -> bool:
        """Release this vehicle's slot after its physical departure."""
        for slot in self.slots:
            if slot.vehicle_id == vehicle_id:
                return slot.release(vehicle_id)
        return False

    def validate(self) -> dict:
        ids = [slot.slot_id for slot in self.slots]
        owners = [
            slot.vehicle_id
            for slot in self.slots
            if slot.status != SlotStatus.AVAILABLE
        ]

        return {
            "capacity": self.capacity,
            "available": self.available_slots,
            "reserved": self.reserved_slots,
            "occupied": self.occupied_slots,
            "unique_slot_ids": len(ids) == len(set(ids)),
            "unique_vehicle_owners": len(owners) == len(set(owners)),
            "all_slots_inside_footprint": all(
                self.geometry.contains(Point(slot.position))
                for slot in self.slots
            ),
        }
