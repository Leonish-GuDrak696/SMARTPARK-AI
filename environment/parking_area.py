"""Parking areas positioned beside city road sections."""

from dataclasses import dataclass, field
from typing import List, Tuple

from environment.parking_slot import ParkingSlot


@dataclass
class ParkingArea:
    area_id: str
    road_section_id: str
    position: Tuple[float, float]
    orientation: str
    side: int
    slots: List[ParkingSlot] = field(default_factory=list)

    @property
    def capacity(self) -> int:
        return len(self.slots)

    @property
    def available_slots(self) -> int:
        return sum(slot.is_available for slot in self.slots)

    @property
    def occupied_slots(self) -> int:
        return sum(
            slot.status.value == "occupied"
            for slot in self.slots
        )

    @property
    def reserved_slots(self) -> int:
        return sum(
            slot.status.value == "reserved"
            for slot in self.slots
        )

    def find_available_slot(self):
        for slot in self.slots:
            if slot.is_available:
                return slot
        return None

    def create_slots(
        self,
        count: int,
        slot_spacing: float = 12.0,
    ) -> None:
        if count < 5:
            raise ValueError("A parking area must contain at least 5 slots.")

        if slot_spacing <= 0:
            raise ValueError("Slot spacing must be positive.")

        if self.slots:
            raise ValueError("Slots have already been created for this area.")

        # Slots are arranged parallel to the road section.
        # The area itself is offset from the road.
        for index in range(count):
            offset = (
                index - (count - 1) / 2
            ) * slot_spacing

            if self.orientation == "horizontal":
                slot_position = (
                    self.position[0] + offset,
                    self.position[1],
                )
            else:
                slot_position = (
                    self.position[0],
                    self.position[1] + offset,
                )

            self.slots.append(
                ParkingSlot(
                    slot_id=f"{self.area_id}_S{index + 1}",
                    position=slot_position,
                )
            )