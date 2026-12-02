"""SMARTPARK-AI city, parking and vehicle simulation environment."""

import random
from itertools import product
from math import hypot
from typing import Dict, List, Optional

from config import SimulationConfig
from environment.parking_grid import ParkingGrid
from environment.parking_area import ParkingArea
from environment.vehicle import Vehicle, VehicleStatus
from environment.navigation import NavigationPlanner
from environment.traffic_controller import RuleBasedTrafficController, TrafficRequest
from environment.junction_conflicts import JunctionConflictMapper
from environment.parking_access_controller import ParkingAccessController
from environment.collision import trajectories_are_safe, trajectory_avoids_obstacle
from environment.terrain import (
    TERRAIN_COLLISION_PENALTY,
    generate_block_terrain,
)


class ParkingEnvironment:
    """Manages the city, vehicles, parking slots and simulation steps."""

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        dynamic_arrivals: bool = False,
    ):
        self.config = config or SimulationConfig()
        self.dynamic_arrivals = dynamic_arrivals
        self.config.validate()

        self.random = random.Random(self.config.random_seed)

        self.grid = ParkingGrid(
            rows=self.config.grid_rows,
            columns=self.config.grid_columns,
            spacing=self.config.road_spacing,
        )

        # Restricted terrain occupies city blocks, not road corridors.
        self.terrain = generate_block_terrain(
            self.grid,
            seed=self.config.random_seed,
            region_count=min(5, (self.config.grid_rows - 1) * (self.config.grid_columns - 1)),
        )
        self.terrain_collision_events = set()
        self.terrain_collision_penalties = {}

        self.navigation = NavigationPlanner(self.grid)
        self.junction_mapper = JunctionConflictMapper(self.grid)
        self.traffic_controller = RuleBasedTrafficController(reservation_ticks=100)
        self.parking_access_controller = ParkingAccessController(
            random_seed=self.config.random_seed
        )
        # Tracks vehicles queued for or holding a parking-area entrance.
        self._parking_access_areas = {}

        # Precompute actual roundabout movements once. Runtime matching uses
        # the same waypoint geometry produced by NavigationPlanner.
        self._junction_movements = [
            movement
            for node in self.grid.intersections
            for movement in self.junction_mapper.movements_at(node)
        ]
        self._junction_pending_movements = {}
        self._junction_active_movements = {}

        # Static central statues are physical obstacles, not visual markers.
        self.static_obstacles = [
            roundabout.statue
            for roundabout in self.grid.get_all_roundabouts().values()
        ]

        self.parking_areas: List[ParkingArea] = []
        self.vehicles: List[Vehicle] = []
        self.simulation_step = 0

        # Dynamic-arrival accounting.
        self.total_requested_vehicles = self.config.autonomous_vehicle_count
        self.arrived_vehicle_count = 0
        self._next_vehicle_number = 1

        # Coordinated traffic recovery state.
        self._coordination_attempt_step = {}
        self._coordinated_recovery_until = {}

        self._generate_parking_areas()

        if not self.dynamic_arrivals:
            self._generate_vehicles()
            self.arrived_vehicle_count = len(self.vehicles)
            self._next_vehicle_number = len(self.vehicles) + 1

    def _generate_parking_areas(self) -> None:
        available_sections = list(self.grid.road_sections)

        selected_sections = self.random.sample(
            available_sections,
            self.config.parking_area_count,
        )

        for index, section in enumerate(selected_sections, start=1):
            side = self.random.choice([-1, 1])
            midpoint_x, midpoint_y = section.midpoint

            if section.orientation == "horizontal":
                area_position = (
                    midpoint_x,
                    midpoint_y + side * self.config.parking_offset,
                )
            else:
                area_position = (
                    midpoint_x + side * self.config.parking_offset,
                    midpoint_y,
                )

            area = ParkingArea(
                area_id=f"PA{index:03d}",
                road_section_id=section.section_id,
                position=area_position,
                orientation=section.orientation,
                side=side,
            )

            area.create_slots(
                count=self.config.slots_per_area,
                slot_spacing=self.config.slot_spacing,
            )

            self.parking_areas.append(area)

    def _generate_vehicles(self) -> None:
        """Create distinct starts on physical directional lane centre-lines."""
        candidates = []
        for section in self.grid.road_sections:
            for from_node, to_node in ((section.start, section.end), (section.end, section.start)):
                lane = self.grid.get_directional_lane(section.section_id, from_node, to_node)
                for fraction in (0.20, 0.35, 0.50, 0.65, 0.80):
                    candidates.append((
                        (lane.start_position[0] + (lane.end_position[0] - lane.start_position[0]) * fraction,
                         lane.start_position[1] + (lane.end_position[1] - lane.start_position[1]) * fraction),
                        lane.end_node,
                    ))

        self.random.shuffle(candidates)
        selected = []
        minimum_separation = 7.0
        for position, node in candidates:
            if all(hypot(position[0] - other[0], position[1] - other[1]) >= minimum_separation
                   for other, _ in selected):
                selected.append((position, node))
            if len(selected) >= self.config.autonomous_vehicle_count:
                break

        if len(selected) < self.config.autonomous_vehicle_count:
            raise ValueError("Not enough distinct directional-lane spawn positions.")

        for index, (position, node) in enumerate(selected, start=1):
            vehicle = Vehicle(
                vehicle_id=f"AV{index:03d}",
                position=position,
                current_intersection=node,
            )
            vehicle._static_obstacle_aware = True
            self.vehicles.append(vehicle)

    def _perimeter_entry_nodes(self):
        """Return road intersections along the outer city boundary."""
        last_row = self.config.grid_rows - 1
        last_column = self.config.grid_columns - 1

        return [
            node
            for node in self.grid.intersections
            if (
                node[0] == 0
                or node[0] == last_row
                or node[1] == 0
                or node[1] == last_column
            )
        ]

    def spawn_vehicle_batch(self, count: int) -> List[str]:
        """Spawn arrivals on inward-facing perimeter lanes, never at statue centres."""
        if not self.dynamic_arrivals:
            raise RuntimeError("Vehicle batches require dynamic_arrivals=True.")
        if count < 0:
            raise ValueError("Arrival batch size cannot be negative.")
        remaining = self.total_requested_vehicles - self.arrived_vehicle_count
        count = min(count, remaining)
        if count <= 0:
            return []

        last_row, last_col = self.grid.rows - 1, self.grid.columns - 1
        entries = []
        for node in self._perimeter_entry_nodes():
            row, col = node
            inward = []
            if row == 0: inward.append((row + 1, col))
            if row == last_row: inward.append((row - 1, col))
            if col == 0: inward.append((row, col + 1))
            if col == last_col: inward.append((row, col - 1))
            for neighbor in inward:
                section = next(sec for sec in self.grid.road_sections if {sec.start, sec.end} == {node, neighbor})
                lane = self.grid.get_directional_lane(section.section_id, node, neighbor)
                fraction = 0.18
                position = (lane.start_position[0] + (lane.end_position[0] - lane.start_position[0]) * fraction,
                            lane.start_position[1] + (lane.end_position[1] - lane.start_position[1]) * fraction)
                entries.append((position, lane.end_node))

        self.random.shuffle(entries)
        spawned_ids = []
        for position, node in entries:
            if len(spawned_ids) >= count:
                break
            if any(not v.is_exited and hypot(position[0] - v.position[0], position[1] - v.position[1]) < 7.0
                   for v in self.vehicles):
                continue
            vehicle_id = f"AV{self._next_vehicle_number:03d}"
            vehicle = Vehicle(vehicle_id=vehicle_id, position=position, current_intersection=node)
            vehicle._static_obstacle_aware = True
            self.vehicles.append(vehicle)
            self._next_vehicle_number += 1
            self.arrived_vehicle_count += 1
            spawned_ids.append(vehicle_id)
        return spawned_ids

    def get_area(self, area_id: str) -> ParkingArea:
        for area in self.parking_areas:
            if area.area_id == area_id:
                return area
        raise KeyError(f"Unknown parking area: {area_id}")

    def get_vehicle(self, vehicle_id: str) -> Vehicle:
        for vehicle in self.vehicles:
            if vehicle.vehicle_id == vehicle_id:
                return vehicle
        raise KeyError(f"Unknown vehicle: {vehicle_id}")

    def assign_parking_target(
        self,
        vehicle_id: str,
        area_id: Optional[str] = None,
    ) -> bool:
        """Reserve a slot and plan a road-following route for a vehicle.

        If area_id is omitted, the closest available slot is selected.
        Returns False when no suitable slot is available.
        """

        vehicle = self.get_vehicle(vehicle_id)

        if vehicle.status == VehicleStatus.PARKED:
            return False

        if vehicle.target_slot_id is not None:
            return False

        candidate_targets = []

        areas = (
            [self.get_area(area_id)]
            if area_id is not None
            else self.parking_areas
        )

        start_node = self.navigation.nearest_intersection(
            vehicle.position
        )

        for area in areas:
            for slot in area.slots:
                if not slot.is_available:
                    continue

                distance = self.navigation.estimate_route_distance(
                    vehicle.position,
                    start_node,
                    area,
                    slot.position,
                )

                candidate_targets.append(
                    (distance, area, slot)
                )

        if not candidate_targets:
            vehicle.status = VehicleStatus.WAITING
            return False

        _, selected_area, selected_slot = min(
            candidate_targets,
            key=lambda item: item[0],
        )

        if not selected_slot.reserve(vehicle.vehicle_id):
            return False

        route = self.navigation.plan_to_area(
            vehicle.position,
            start_node,
            selected_area,
            selected_slot.position,
        )

        if not route:
            selected_slot.release(vehicle.vehicle_id)
            vehicle.status = VehicleStatus.WAITING
            return False

        vehicle.current_intersection = start_node
        vehicle._static_obstacle_aware = True
        vehicle.target_area_id = selected_area.area_id
        vehicle.target_slot_id = selected_slot.slot_id
        vehicle._traffic_inactive = False
        vehicle.set_route(route)

        return True

    def dispatch_all_vehicles(self) -> Dict[str, int]:
        """Assign available parking slots without dispatching excess vehicles."""

        assigned = 0
        waiting = 0

        for vehicle in self.vehicles:
            if vehicle.status not in (
                VehicleStatus.IDLE,
                VehicleStatus.WAITING,
            ):
                continue

            # Do not attempt allocation when every slot is already
            # occupied or reserved.
            if self.total_available_slots == 0:
                break

            if self.assign_parking_target(vehicle.vehicle_id):
                assigned += 1
            else:
                waiting += 1

        # Mark excess vehicles that never entered active traffic.
        for vehicle in self.vehicles:
            if vehicle.status == VehicleStatus.IDLE and vehicle.target_slot_id is None:
                vehicle._traffic_inactive = True

        unassigned = sum(
            vehicle.status == VehicleStatus.IDLE
            and vehicle.target_slot_id is None
            for vehicle in self.vehicles
        )

        return {
            "assigned": assigned,
            "waiting": waiting,
            "unassigned": unassigned,
            "capacity_reached": self.total_available_slots == 0,
        }

    @staticmethod
    def _junction_points_equal(first, second, tolerance=1e-4):
        return hypot(first[0] - second[0], first[1] - second[1]) <= tolerance

    @staticmethod
    def _normalized_junction_path(path):
        points = []
        for point in path:
            if not points or hypot(
                point[0] - points[-1][0],
                point[1] - points[-1][1],
            ) > 1e-6:
                points.append(point)
        return points

    def _find_route_junction_movement(self, vehicle):
        """Find the next exact mapper-generated movement in this vehicle's route."""
        route = vehicle.route
        if not route:
            return None

        for movement in self._junction_movements:
            path = self._normalized_junction_path(movement.path)
            if len(path) < 2:
                continue

            # Normal route: approach point is still present.
            length = len(path)
            first_start = max(0, vehicle.waypoint_index - 1)

            for start in range(first_start, len(route) - length + 1):
                if all(
                    self._junction_points_equal(route[start + offset], point)
                    for offset, point in enumerate(path)
                ):
                    return movement, start

            # A route may begin exactly at the approach point, in which case
            # plan_to_area removes that already-reached first waypoint.
            suffix = path[1:]
            if len(suffix) <= len(route):
                for start in range(max(0, vehicle.waypoint_index - 1),
                                   len(route) - len(suffix) + 1):
                    if all(
                        self._junction_points_equal(route[start + offset], point)
                        for offset, point in enumerate(suffix)
                    ):
                        return movement, -1

        return None

    def _vehicle_has_reached_junction_approach(self, vehicle, movement, approach_index):
        if approach_index < 0:
            return True

        if vehicle.waypoint_index > approach_index:
            return True

        approach = movement.path[0]
        return self._junction_points_equal(vehicle.position, approach)

    def _junction_reservation_cleared(self, vehicle, movement):
        """Require the vehicle to pass the outbound clearance envelope."""
        path = self._normalized_junction_path(movement.path)
        if len(path) < 2:
            return False

        before, departure = path[-2], path[-1]
        dx = departure[0] - before[0]
        dy = departure[1] - before[1]
        length = hypot(dx, dy)

        if length <= 1e-9:
            return False

        ux, uy = dx / length, dy / length
        travelled_beyond_departure = (
            (vehicle.position[0] - departure[0]) * ux
            + (vehicle.position[1] - departure[1]) * uy
        )

        clearance = (
            self.junction_mapper.vehicle_radius
            + self.junction_mapper.cell_size * (2.0 ** 0.5) / 2.0
            + 1.0
        )
        return travelled_beyond_departure >= clearance

    def _release_cleared_junction_reservations(self):
        for reservation in self.traffic_controller.active_reservations():
            vehicle_id = reservation.vehicle_id
            vehicle = next(
                (item for item in self.vehicles if item.vehicle_id == vehicle_id),
                None,
            )

            # A parked or exited vehicle has completed its physical journey.
            # Its old junction reservation must not block subsequent traffic.
            if vehicle is None or vehicle.status in (
                VehicleStatus.PARKED,
                VehicleStatus.EXITED,
            ):
                self.traffic_controller.release(vehicle_id)
                self._junction_active_movements.pop(vehicle_id, None)
                self._junction_pending_movements.pop(vehicle_id, None)
                continue

            movement = self._junction_active_movements.get(vehicle_id)

            if movement is None:
                # Missing movement metadata is not proof of physical clearance.
                self.traffic_controller.extend(vehicle_id, self.simulation_step)
                continue

            if self._junction_reservation_cleared(vehicle, movement):
                self.traffic_controller.record_passage(
                    reservation.intersection,
                    reservation.approach,
                    self.simulation_step,
                )
                self.traffic_controller.release(vehicle_id)
                self._junction_active_movements.pop(vehicle_id, None)
                self._junction_pending_movements.pop(vehicle_id, None)
            elif reservation.is_overdue(self.simulation_step):
                self.traffic_controller.extend(vehicle_id, self.simulation_step)

    def _prepare_junction_control(self, vehicles):
        """Register approach arrivals, schedule reservations, and retain grants."""
        self._release_cleared_junction_reservations()

        for vehicle in vehicles:
            vehicle_id = vehicle.vehicle_id

            # An active reservation belongs to the physical movement already
            # in progress. Do not replace it because of route replanning.
            if self.traffic_controller.is_reserved(vehicle_id):
                continue

            found = self._find_route_junction_movement(vehicle)
            previous = self._junction_pending_movements.get(vehicle_id)

            if found is None:
                if self.traffic_controller.is_waiting(vehicle_id):
                    self.traffic_controller.cancel_request(vehicle_id)
                self._junction_pending_movements.pop(vehicle_id, None)
                continue

            movement, approach_index = found

            if previous is not None and (
                previous[0].intersection != movement.intersection
                or previous[0].movement_id != movement.movement_id
            ):
                self.traffic_controller.cancel_request(vehicle_id)

            self._junction_pending_movements[vehicle_id] = (
                movement,
                approach_index,
            )

            if not self._vehicle_has_reached_junction_approach(
                vehicle, movement, approach_index
            ):
                continue

            if not self.traffic_controller.is_waiting(vehicle_id):
                self.traffic_controller.submit_request(
                    TrafficRequest(
                        vehicle_id=vehicle_id,
                        intersection=movement.intersection,
                        approach=movement.approach,
                        arrival_tick=self.simulation_step,
                        conflict_zones=movement.conflict_zones,
                        movement=movement.movement_id,
                    )
                )

        granted = self.traffic_controller.schedule(self.simulation_step)

        for reservation in granted:
            pending = self._junction_pending_movements.get(reservation.vehicle_id)
            if pending is not None:
                self._junction_active_movements[reservation.vehicle_id] = pending[0]

    def _junction_may_move(self, vehicle):
        """Prevent entry into a junction until its movement is reserved."""
        vehicle_id = vehicle.vehicle_id

        if self.traffic_controller.is_reserved(vehicle_id):
            return True

        pending = self._junction_pending_movements.get(vehicle_id)
        if pending is None:
            return True

        movement, approach_index = pending
        if not self._vehicle_has_reached_junction_approach(
            vehicle, movement, approach_index
        ):
            return True

        # The vehicle has reached the waiting point but has not received
        # permission to enter the roundabout.
        return False

    def _vehicle_at_parking_access(self, vehicle):
        """True when the vehicle has reached the final parking approach point."""
        return (
            vehicle.target_area_id is not None
            and vehicle.target_slot_id is not None
            and bool(vehicle.route)
            and vehicle.waypoint_index >= len(vehicle.route) - 1
        )

    def _prepare_parking_access_control(self, vehicles):
        """Queue vehicles at the parking entrance and grant free-area turns."""
        # A parked/exited vehicle has physically completed its access maneuver.
        for reservation in self.parking_access_controller.active_reservations():
            vehicle = next(
                (item for item in self.vehicles
                 if item.vehicle_id == reservation.vehicle_id),
                None,
            )
            if vehicle is None or vehicle.status in (
                VehicleStatus.PARKED,
                VehicleStatus.EXITED,
            ):
                self.parking_access_controller.release(
                    reservation.area_id, reservation.vehicle_id
                )
                self._parking_access_areas.pop(reservation.vehicle_id, None)

        for vehicle in vehicles:
            vehicle_id = vehicle.vehicle_id
            tracked_area = self._parking_access_areas.get(vehicle_id)
            active_area = (
                tracked_area
                if tracked_area and self.parking_access_controller.is_authorized(
                    tracked_area, vehicle_id
                )
                else None
            )

            # A pending request is valid only while the vehicle remains at
            # the final approach. Active reservations are never cancelled here.
            if (
                tracked_area
                and active_area is None
                and (
                    vehicle.target_area_id != tracked_area
                    or not self._vehicle_at_parking_access(vehicle)
                )
            ):
                self.parking_access_controller.cancel_request(
                    tracked_area, vehicle_id
                )
                self._parking_access_areas.pop(vehicle_id, None)
                tracked_area = None

            if (
                vehicle.status == VehicleStatus.NAVIGATING
                and vehicle.target_area_id
                and self._vehicle_at_parking_access(vehicle)
            ):
                area_id = vehicle.target_area_id
                accepted = self.parking_access_controller.request_access(
                    area_id, vehicle_id, self.simulation_step
                )
                if accepted:
                    self._parking_access_areas[vehicle_id] = area_id

        self.parking_access_controller.schedule(self.simulation_step)

    def _parking_access_may_move(self, vehicle):
        """Hold a vehicle at the approach until its area's access turn is granted."""
        area_id = vehicle.target_area_id
        if not area_id or not self._vehicle_at_parking_access(vehicle):
            # A vehicle already holding a turn may finish even if its route
            # metadata changes during the maneuver.
            tracked = self._parking_access_areas.get(vehicle.vehicle_id)
            return bool(
                tracked
                and self.parking_access_controller.is_authorized(
                    tracked, vehicle.vehicle_id
                )
            ) or True

        return self.parking_access_controller.is_authorized(
            area_id, vehicle.vehicle_id
        )

    def step(self) -> Dict[str, int]:
        """Advance vehicles with coordinated, collision-safe movement."""

        navigating = [
            vehicle for vehicle in self.vehicles
            if vehicle.status == VehicleStatus.NAVIGATING
        ]

        if not navigating:
            self._release_cleared_junction_reservations()
            self.simulation_step += 1
            return {
                "step": self.simulation_step,
                "moved": 0,
                "blocked": 0,
                "newly_parked": 0,
                "parked_total": sum(v.is_parked for v in self.vehicles),
            }

        self._prepare_junction_control(navigating)
        self._prepare_parking_access_control(navigating)

        # Rotate priority each tick to prevent permanent ordering preference.
        offset = self.simulation_step % len(navigating)
        ordered = navigating[offset:] + navigating[:offset]

        # Vehicles are physical obstacles by default, including stationary
        # IDLE vehicles. Only explicitly undispatched vehicles are excluded.
        physical_vehicles = [
            vehicle for vehicle in self.vehicles
            if not vehicle.is_exited
            and not getattr(vehicle, "_traffic_inactive", False)
        ]

        starts = {
            vehicle.vehicle_id: vehicle.position
            for vehicle in physical_vehicles
        }

        proposals = {
            vehicle.vehicle_id: (
                vehicle.next_position()
                if vehicle.has_route
                else vehicle.position
            )
            for vehicle in ordered
        }

        # Initially consider every vehicle with an actual movement proposal.
        active = {
            vehicle.vehicle_id
            for vehicle in ordered
            if (
                proposals[vehicle.vehicle_id] != starts[vehicle.vehicle_id]
                and self._junction_may_move(vehicle)
                and self._parking_access_may_move(vehicle)
            )
        }

        # Resolve conflicts until every remaining movement is safe both
        # against other accepted movements and against stationary vehicles.
        while True:
            # Reject any proposed segment that intersects a statue's expanded
            # collision circle. The vehicle-to-vehicle resolver below remains
            # unchanged and still checks continuous trajectories.
            obstacle_loser = None
            for vehicle in ordered:
                vehicle_id = vehicle.vehicle_id
                if vehicle_id not in active:
                    continue

                # Terrain is a physical boundary for every vehicle, independent
                # of the legacy static-obstacle-awareness flag.
                hit_region = next(
                    (
                        region for region in self.terrain.regions
                        if region.intersects_segment(
                            starts[vehicle_id],
                            proposals[vehicle_id],
                            clearance=vehicle.radius,
                        )
                    ),
                    None,
                )
                if hit_region is not None:
                    event = (vehicle_id, hit_region.region_id)
                    if event not in self.terrain_collision_events:
                        self.terrain_collision_events.add(event)
                        self.terrain_collision_penalties[vehicle_id] = (
                            self.terrain_collision_penalties.get(vehicle_id, 0.0)
                            + TERRAIN_COLLISION_PENALTY
                        )
                    obstacle_loser = vehicle_id
                    break

                if not getattr(vehicle, "_static_obstacle_aware", False):
                    continue

                for obstacle in getattr(self, "static_obstacles", ()):
                    if not trajectory_avoids_obstacle(
                        starts[vehicle_id], proposals[vehicle_id], vehicle.radius,
                        obstacle.center, obstacle.radius,
                    ):
                        obstacle_loser = vehicle_id
                        break
                if obstacle_loser is not None:
                    break
            if obstacle_loser is not None:
                active.remove(obstacle_loser)
                continue

            active_ordered = [
                vehicle for vehicle in ordered
                if vehicle.vehicle_id in active
            ]

            conflict_loser = None

            # First, find conflicts between two proposed trajectories.
            for index, first in enumerate(active_ordered):
                for second in active_ordered[index + 1:]:
                    if not trajectories_are_safe(
                        starts[first.vehicle_id],
                        proposals[first.vehicle_id],
                        first.radius,
                        starts[second.vehicle_id],
                        proposals[second.vehicle_id],
                        second.radius,
                    ):
                        # The later vehicle in the rotating priority order
                        # yields and becomes stationary for this tick.
                        conflict_loser = second.vehicle_id
                        break

                if conflict_loser is not None:
                    break

            if conflict_loser is not None:
                active.remove(conflict_loser)
                continue

            # Any vehicle not in active will remain at its starting position.
            stationary = [
                vehicle for vehicle in physical_vehicles
                if vehicle.vehicle_id not in active
            ]

            newly_blocked = None

            for vehicle in active_ordered:
                vehicle_id = vehicle.vehicle_id

                for other in stationary:
                    other_position = starts[other.vehicle_id]

                    if not trajectories_are_safe(
                        starts[vehicle_id],
                        proposals[vehicle_id],
                        vehicle.radius,
                        other_position,
                        other_position,
                        other.radius,
                    ):
                        newly_blocked = vehicle_id
                        break

                if newly_blocked is not None:
                    break

            if newly_blocked is not None:
                active.remove(newly_blocked)
                continue

            # No remaining movement conflicts with another movement or
            # with a vehicle that must remain stationary.
            break

        moved = 0
        blocked = 0
        newly_parked = 0

        # Commit only after the complete movement set has been validated.
        for vehicle in ordered:
            vehicle_id = vehicle.vehicle_id

            if proposals[vehicle_id] == starts[vehicle_id]:
                continue

            if vehicle_id in active:
                vehicle.commit_position(proposals[vehicle_id])
                moved += 1
            else:
                vehicle.mark_blocked()
                blocked += 1

        # Roaming time advances on every simulation tick, including
        # ticks where a vehicle is blocked by traffic.
        for vehicle in ordered:
            if (
                vehicle.roaming
                and not vehicle.exiting
                and not vehicle.is_exited
            ):
                vehicle.roaming_steps = min(50, vehicle.roaming_steps + 1)

                if vehicle.roaming_steps >= 50:
                    vehicle.exit_requested = True
                    self._start_vehicle_exit(vehicle)

        # Complete parking, roaming-route and exit-route destinations.
        for vehicle in ordered:
            if (
                vehicle.status == VehicleStatus.NAVIGATING
                and not vehicle.has_route
            ):
                self._complete_parking(vehicle)
                newly_parked += int(vehicle.is_parked)

        # First try coordinated recovery for persistent traffic clusters.
        self._recover_congested_groups()

        # Keep individual recovery as a fallback, but do not let it
        # immediately overwrite a recently coordinated route.
        for vehicle in ordered:
            if (
                vehicle.status == VehicleStatus.NAVIGATING
                and vehicle.blocked_steps >= 12
                and vehicle.blocked_steps % 12 == 0
                and self.simulation_step
                    >= self._coordinated_recovery_until.get(
                        vehicle.vehicle_id, 0
                    )
            ):
                self._recover_blocked_vehicle(vehicle)

        self.simulation_step += 1

        return {
            "step": self.simulation_step,
            "moved": moved,
            "blocked": blocked,
            "newly_parked": newly_parked,
            "parked_total": sum(v.is_parked for v in self.vehicles),
        }

    @staticmethod
    def _recovery_routes_equal(first, second) -> bool:
        return (
            len(first) == len(second)
            and all(
                hypot(a[0] - b[0], a[1] - b[1]) <= 1e-6
                for a, b in zip(first, second)
            )
        )

    @staticmethod
    def _position_on_route_segment(position, start, end) -> bool:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        px = position[0] - start[0]
        py = position[1] - start[1]
        length_squared = dx * dx + dy * dy

        return (
            length_squared > 1e-12
            and abs(px * dy - py * dx) <= 1e-6
            and -1e-6 <= px * dx + py * dy <= length_squared + 1e-6
        )

    @staticmethod
    def _first_route_position(vehicle: Vehicle, route):
        if not route:
            return vehicle.position

        target = route[0]
        dx = target[0] - vehicle.position[0]
        dy = target[1] - vehicle.position[1]
        length = hypot(dx, dy)

        if length <= 1e-9:
            return vehicle.position

        travel = min(vehicle.speed, length)
        return (
            vehicle.position[0] + dx / length * travel,
            vehicle.position[1] + dy / length * travel,
        )

    def _recovery_candidates(self, vehicle: Vehicle):
        if not vehicle.target_area_id or not vehicle.target_slot_id:
            return []

        area = self.get_area(vehicle.target_area_id)
        slot = next(
            (
                item for item in area.slots
                if item.slot_id == vehicle.target_slot_id
            ),
            None,
        )
        if slot is None:
            return []

        current_route = vehicle.route[vehicle.waypoint_index:]
        candidates = [current_route]
        node = self.navigation.nearest_intersection(vehicle.position)

        for neighbor in self.grid.get_neighbors(node):
            route = self.navigation.plan_to_area(
                vehicle.position,
                node,
                area,
                slot.position,
                excluded_edges={(node, neighbor)},
            )

            # If the vehicle is already travelling along the first
            # segment, do not send it backwards to that segment's start.
            if (
                len(route) >= 2
                and self._position_on_route_segment(
                    vehicle.position, route[0], route[1]
                )
            ):
                route = route[1:]

            if not route:
                continue

            if not any(
                self._recovery_routes_equal(route, existing)
                for existing in candidates
            ):
                candidates.append(route)

        return candidates

    def _coordinate_traffic_group(self, group) -> bool:
        if any(self.traffic_controller.is_reserved(v.vehicle_id) for v in group):
            return False
        if any(v.vehicle_id in self._parking_access_areas for v in group):
            return False
        """Choose a jointly safe set of routes for a small blocked cluster."""

        if len(group) < 2:
            return False

        options = [
            self._recovery_candidates(vehicle)
            for vehicle in group
        ]
        if any(not candidates for candidates in options):
            return False

        group_ids = {vehicle.vehicle_id for vehicle in group}
        best_distance = float("inf")
        best_combination = None

        for combination in product(*options):
            proposals = {
                vehicle.vehicle_id: self._first_route_position(
                    vehicle, route
                )
                for vehicle, route in zip(group, combination)
            }

            safe = True
            for vehicle in group:
                if not getattr(vehicle, "_static_obstacle_aware", False):
                    continue
                proposed = proposals[vehicle.vehicle_id]
                if any(not trajectory_avoids_obstacle(
                    vehicle.position, proposed, vehicle.radius,
                    obstacle.center, obstacle.radius,
                ) for obstacle in self.static_obstacles):
                    safe = False
                    break
            if not safe:
                continue

            # Check every pair of coordinated movements.
            for index, first in enumerate(group):
                for second in group[index + 1:]:
                    if not trajectories_are_safe(
                        first.position,
                        proposals[first.vehicle_id],
                        first.radius,
                        second.position,
                        proposals[second.vehicle_id],
                        second.radius,
                    ):
                        safe = False
                        break
                if not safe:
                    break

            if not safe:
                continue

            # Treat vehicles outside this group as stationary for this
            # conservative first-tick feasibility check.
            for vehicle in group:
                for other in self.vehicles:
                    if other.vehicle_id in group_ids:
                        continue

                    if not trajectories_are_safe(
                        vehicle.position,
                        proposals[vehicle.vehicle_id],
                        vehicle.radius,
                        other.position,
                        other.position,
                        other.radius,
                    ):
                        safe = False
                        break
                if not safe:
                    break

            if not safe:
                continue

            total_distance = 0.0
            for vehicle, route in zip(group, combination):
                previous = vehicle.position
                for point in route:
                    total_distance += hypot(
                        point[0] - previous[0],
                        point[1] - previous[1],
                    )
                    previous = point

            if total_distance < best_distance:
                best_distance = total_distance
                best_combination = combination

        if best_combination is None:
            return False

        # Apply only after the complete combination has passed validation.
        for vehicle, route in zip(group, best_combination):
            vehicle.set_route(route)
            vehicle.current_intersection = (
                self.navigation.nearest_intersection(vehicle.position)
            )
            self._coordinated_recovery_until[vehicle.vehicle_id] = (
                self.simulation_step + 48
            )

        return True

    def _recover_congested_groups(self) -> int:
        """Replan persistent multi-vehicle clusters near the same junction."""

        clusters = {}

        for vehicle in self.vehicles:
            if (
                vehicle.status != VehicleStatus.NAVIGATING
                or vehicle.roaming
                or vehicle.exiting
            ):
                continue

            node = self.navigation.nearest_intersection(vehicle.position)
            clusters.setdefault(node, []).append(vehicle)

        recovered = 0

        for node, vehicles in clusters.items():
            # Avoid combinatorial growth: coordinate the four most
            # persistently blocked vehicles in any one cluster.
            eligible = [
                vehicle for vehicle in vehicles
                if vehicle.total_blocked_steps >= 120
            ]

            if len(eligible) < 2:
                continue

            last_attempt = self._coordination_attempt_step.get(node, -10**9)
            if self.simulation_step - last_attempt < 24:
                continue

            self._coordination_attempt_step[node] = self.simulation_step
            group = sorted(
                eligible,
                key=lambda vehicle: vehicle.total_blocked_steps,
                reverse=True,
            )[:4]

            if self._coordinate_traffic_group(group):
                recovered += len(group)

        return recovered

    def _recover_blocked_vehicle(self, vehicle: Vehicle) -> bool:
        if self.traffic_controller.is_reserved(vehicle.vehicle_id):
            return False
        if vehicle.vehicle_id in self._parking_access_areas:
            return False
        """Replan from the vehicle's current directed lane without centre-node shortcuts."""
        if vehicle.roaming and not vehicle.exiting:
            if vehicle.exit_requested or vehicle.roaming_steps >= 50:
                vehicle.exit_requested = True
                return self._start_vehicle_exit(vehicle)
            return self._plan_roaming_route(vehicle)
        if not vehicle.target_area_id or not vehicle.target_slot_id:
            return False
        area = self.get_area(vehicle.target_area_id)
        slot = next((candidate for candidate in area.slots
                     if candidate.slot_id == vehicle.target_slot_id), None)
        if slot is None:
            return False
        for roundabout in self.grid.get_all_roundabouts().values():
            center = roundabout.center
            radial_distance = hypot(vehicle.position[0] - center[0], vehicle.position[1] - center[1])
            if 17.0 <= radial_distance <= 27.0:
                # Keep the already collision-validated arc; a lane-based
                # replan from the ring could cut across the statue.
                return False
        current_node = self.navigation.nearest_intersection(vehicle.position)
        remaining = vehicle.route[vehicle.waypoint_index:]

        # Consider directed-lane alternatives, not just the same shortest
        # route. A recovery candidate must have a collision-safe first step
        # against every other physical vehicle, including reservation holders.
        candidates = self._recovery_candidates(vehicle)
        physical_vehicles = [
            other for other in self.vehicles
            if other.vehicle_id != vehicle.vehicle_id
            and not other.is_exited
            and not getattr(other, "_traffic_inactive", False)
        ]

        safe_candidates = []

        for route in candidates:
            if not route or self._recovery_routes_equal(route, remaining):
                continue

            proposed = self._first_route_position(vehicle, route)
            if hypot(
                proposed[0] - vehicle.position[0],
                proposed[1] - vehicle.position[1],
            ) <= 1e-9:
                continue

            safe = all(
                trajectories_are_safe(
                    vehicle.position,
                    proposed,
                    vehicle.radius,
                    other.position,
                    other.position,
                    other.radius,
                )
                for other in physical_vehicles
            )

            if safe:
                route_distance = sum(
                    hypot(
                        route[i][0] - (
                            vehicle.position[0] if i == 0 else route[i - 1][0]
                        ),
                        route[i][1] - (
                            vehicle.position[1] if i == 0 else route[i - 1][1]
                        ),
                    )
                    for i in range(len(route))
                )
                safe_candidates.append((route_distance, route))

        if not safe_candidates:
            return False

        _, alternative_route = min(
            safe_candidates,
            key=lambda candidate: candidate[0],
        )

        vehicle.set_route(alternative_route)
        vehicle.current_intersection = current_node
        return True

    def _graph_route_from_position(self, vehicle: Vehicle, destination) -> List[tuple]:
        """Build a roaming route using the same lane/roundabout geometry as parking routes."""
        return self.navigation.plan_to_node_route(vehicle.position, destination)

    def _plan_roaming_route(self, vehicle: Vehicle) -> bool:
        """Give an unallocated vehicle another safe road-network route."""

        if vehicle.exiting or vehicle.is_exited:
            return False

        current_node = self.navigation.nearest_intersection(
            vehicle.position
        )
        destinations = [
            node for node in self.grid.intersections
            if node != current_node
        ]

        self.random.shuffle(destinations)

        for destination in destinations:
            route = self._graph_route_from_position(
                vehicle,
                destination,
            )
            if route:
                vehicle.set_route(route)
                return True

        return False

    def _start_roaming(self, vehicle: Vehicle) -> bool:
        """Start the minimum roaming period for an unallocated vehicle."""

        if vehicle.is_exited or vehicle.target_slot_id:
            return False

        vehicle._static_obstacle_aware = True
        vehicle.roaming = True
        vehicle.roaming_steps = 0
        vehicle.exit_requested = False
        vehicle.exiting = False
        return self._plan_roaming_route(vehicle)

    def _start_vehicle_exit(self, vehicle: Vehicle) -> bool:
        if self.traffic_controller.is_reserved(vehicle.vehicle_id):
            return False
        """Route a roaming vehicle through a perimeter roundabout and physically outside."""
        if vehicle.is_exited:
            return False
        # If the vehicle is currently circulating through a junction, let its
        # already-safe arc reach the outbound lane before planning an exit.
        for roundabout in self.grid.get_all_roundabouts().values():
            center = roundabout.center
            radial_distance = hypot(vehicle.position[0] - center[0], vehicle.position[1] - center[1])
            if 17.0 <= radial_distance <= 27.0:
                return False
        perimeter_nodes = [
            node for node in self.grid.intersections
            if node[0] == 0 or node[0] == self.grid.rows - 1
            or node[1] == 0 or node[1] == self.grid.columns - 1
        ]
        candidates = []
        for node in perimeter_nodes:
            route = self.navigation.plan_to_exit(vehicle.position, node)
            if not route:
                continue
            distance = sum(hypot(point[0] - previous[0], point[1] - previous[1])
                           for previous, point in zip([vehicle.position] + route[:-1], route))
            candidates.append((distance, route))
        if not candidates:
            return False
        _, route = min(candidates, key=lambda item: item[0])
        vehicle.exit_requested = False
        vehicle.exiting = True
        vehicle.set_route(route)
        return True

    def _complete_parking(self, vehicle: Vehicle) -> None:
        if vehicle.exiting:
            vehicle.finish_route()
            vehicle.status = VehicleStatus.EXITED
            vehicle.roaming = False
            return

        if vehicle.roaming and not vehicle.target_slot_id:
            vehicle.finish_route()

            if vehicle.exit_requested or vehicle.roaming_steps >= 50:
                vehicle.exit_requested = True
                self._start_vehicle_exit(vehicle)
            else:
                self._plan_roaming_route(vehicle)
            return

        if not vehicle.target_area_id or not vehicle.target_slot_id:
            vehicle.status = VehicleStatus.IDLE
            vehicle.finish_route()
            return

        area = self.get_area(vehicle.target_area_id)

        slot = next(
            (
                item
                for item in area.slots
                if item.slot_id == vehicle.target_slot_id
            ),
            None,
        )

        if slot is None or not slot.occupy(vehicle.vehicle_id):
            vehicle.status = VehicleStatus.WAITING
            return

        vehicle.position = slot.position
        vehicle.status = VehicleStatus.PARKED
        vehicle.finish_route()
        self.parking_access_controller.release(
            area.area_id, vehicle.vehicle_id
        )
        self._parking_access_areas.pop(vehicle.vehicle_id, None)

    def run(self, max_steps: int = 1000) -> Dict[str, int]:
        """Dispatch vehicles and simulate until parking completes or the step limit is reached."""

        if max_steps < 0:
            raise ValueError("max_steps cannot be negative.")

        self.dispatch_all_vehicles()

        for _ in range(max_steps):
            active = any(
                vehicle.status == VehicleStatus.NAVIGATING
                for vehicle in self.vehicles
            )

            if not active:
                break

            self.step()

        parked = sum(v.is_parked for v in self.vehicles)
        waiting = sum(
            v.status == VehicleStatus.WAITING
            for v in self.vehicles
        )
        still_navigating = sum(
            v.status == VehicleStatus.NAVIGATING
            for v in self.vehicles
        )
        unaccommodated = sum(
            v.target_slot_id is None and not v.is_parked
            for v in self.vehicles
        )
        parking_full = (
            self.total_parking_capacity > 0
            and self.total_occupied_slots >= self.total_parking_capacity
        )

        if still_navigating:
            termination_reason = "max_steps_reached"
        elif parking_full and unaccommodated:
            termination_reason = "capacity_reached"
        else:
            termination_reason = "completed"

        return {
            "steps_executed": self.simulation_step,
            "parked": parked,
            "waiting": waiting,
            "still_navigating": still_navigating,
            "unaccommodated": unaccommodated,
            "parking_full": parking_full,
            "termination_reason": termination_reason,
        }
    @property
    def total_parking_capacity(self) -> int:
        return sum(area.capacity for area in self.parking_areas)

    @property
    def total_available_slots(self) -> int:
        return sum(area.available_slots for area in self.parking_areas)

    @property
    def total_occupied_slots(self) -> int:
        return sum(area.occupied_slots for area in self.parking_areas)

    def get_environment_summary(self) -> Dict:
        return {
            "intersections": self.grid.intersection_count,
            "road_sections": self.grid.road_section_count,
            "parking_areas": len(self.parking_areas),
            "slots_per_area": self.config.slots_per_area,
            "total_parking_capacity": self.total_parking_capacity,
            "autonomous_vehicles": len(self.vehicles),
            "available_slots": self.total_available_slots,
            "occupied_slots": self.total_occupied_slots,
            "road_network_connected": self.grid.is_connected(),
        }

    def reset(self) -> Dict:
        """Rebuild the environment and reset all simulation state."""

        self.random = random.Random(self.config.random_seed)
        self.parking_areas = []
        self.vehicles = []
        self.simulation_step = 0
        self.traffic_controller.reset()
        self.parking_access_controller.reset()
        self._parking_access_areas.clear()
        self._junction_pending_movements.clear()
        self._junction_active_movements.clear()
        self.arrived_vehicle_count = 0
        self._next_vehicle_number = 1
        self._coordination_attempt_step = {}
        self._coordinated_recovery_until = {}

        self._generate_parking_areas()

        if not self.dynamic_arrivals:
            self._generate_vehicles()
            self.arrived_vehicle_count = len(self.vehicles)
            self._next_vehicle_number = len(self.vehicles) + 1

        return self.get_environment_summary()