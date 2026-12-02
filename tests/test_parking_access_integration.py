from dataclasses import replace
from config import create_config
from environment.parking_env import ParkingEnvironment
from environment.vehicle import VehicleStatus


def make_environment():
    config = replace(
        create_config(
            parking_area_count=1,
            slots_per_area=5,
            autonomous_vehicle_count=2,
        ),
        random_seed=42,
    )
    return ParkingEnvironment(config)


def place_at_access(env, vehicle, area):
    assert env.assign_parking_target(vehicle.vehicle_id, area.area_id)
    assert len(vehicle.route) >= 1

    # Simulate arrival at the final approach point, immediately before
    # the vehicle's final movement into its reserved parking slot.
    vehicle.position = (
        vehicle.route[-2] if len(vehicle.route) >= 2
        else vehicle.position
    )
    vehicle.waypoint_index = len(vehicle.route) - 1
    vehicle.status = VehicleStatus.NAVIGATING


def test_only_one_vehicle_gets_same_area_access_turn():
    env = make_environment()
    area = env.parking_areas[0]
    first, second = env.vehicles

    place_at_access(env, first, area)
    place_at_access(env, second, area)

    env._prepare_parking_access_control([first, second])

    assert (
        env.parking_access_controller.is_authorized(area.area_id, first.vehicle_id)
        != env.parking_access_controller.is_authorized(area.area_id, second.vehicle_id)
    )

    winner = next(
        vehicle for vehicle in (first, second)
        if env.parking_access_controller.is_authorized(
            area.area_id, vehicle.vehicle_id
        )
    )
    loser = second if winner is first else first

    assert env._parking_access_may_move(winner)
    assert not env._parking_access_may_move(loser)


def test_next_queued_vehicle_gets_turn_after_first_parks():
    env = make_environment()
    area = env.parking_areas[0]
    first, second = env.vehicles

    place_at_access(env, first, area)
    place_at_access(env, second, area)
    env._prepare_parking_access_control([first, second])

    winner = next(
        vehicle for vehicle in (first, second)
        if env.parking_access_controller.is_authorized(
            area.area_id, vehicle.vehicle_id
        )
    )
    loser = second if winner is first else first

    winner.status = VehicleStatus.PARKED
    env._prepare_parking_access_control([loser])

    assert env.parking_access_controller.is_authorized(
        area.area_id, loser.vehicle_id
    )
    assert env._parking_access_may_move(loser)


def test_waiting_vehicle_keeps_its_original_queue_request():
    env = make_environment()
    area = env.parking_areas[0]
    first, second = env.vehicles

    place_at_access(env, first, area)
    place_at_access(env, second, area)
    env._prepare_parking_access_control([first, second])

    queued = [
        vehicle for vehicle in (first, second)
        if env.parking_access_controller.is_waiting(
            area.area_id, vehicle.vehicle_id
        )
    ]
    assert len(queued) == 1

    waiting_vehicle = queued[0]
    original_request = env.parking_access_controller.waiting_requests(
        area.area_id
    )[0]

    # Repeated preparation must not change the vehicle's original arrival.
    env._prepare_parking_access_control([waiting_vehicle])
    updated_request = env.parking_access_controller.waiting_requests(
        area.area_id
    )[0]

    assert updated_request == original_request
