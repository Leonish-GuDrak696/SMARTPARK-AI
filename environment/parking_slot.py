"""Individual parking slot representation."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class SlotStatus(str, Enum):
    AVAILABLE = "available"
    RESERVED = "reserved"
    OCCUPIED = "occupied"


@dataclass
class ParkingSlot:
    slot_id: str
    position: Tuple[float, float]
    status: SlotStatus = SlotStatus.AVAILABLE
    vehicle_id: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return self.status == SlotStatus.AVAILABLE

    def reserve(self, vehicle_id: str) -> bool:
        if not vehicle_id:
            raise ValueError("Vehicle ID cannot be empty.")

        if not self.is_available:
            return False

        self.status = SlotStatus.RESERVED
        self.vehicle_id = vehicle_id
        return True

    def occupy(self, vehicle_id: str) -> bool:
        if self.status != SlotStatus.RESERVED:
            return False

        if self.vehicle_id != vehicle_id:
            return False

        self.status = SlotStatus.OCCUPIED
        return True

    def release(self, vehicle_id: str) -> bool:
        if self.vehicle_id != vehicle_id:
            return False

        if self.status == SlotStatus.AVAILABLE:
            return False

        self.status = SlotStatus.AVAILABLE
        self.vehicle_id = None
        return True