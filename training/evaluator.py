"""Evaluate learned allocation against the nearest-slot baseline."""

from dataclasses import replace

from environment.parking_env import ParkingEnvironment
from environment.vehicle import VehicleStatus
from agents.action_manager import ActionManager


def _finish_simulation(env, max_steps):
    for _ in range(max_steps):
        if not any(
            v.status == VehicleStatus.NAVIGATING for v in env.vehicles
        ):
            break
        env.step()

    return {
        "parked": sum(v.is_parked for v in env.vehicles),
        "waiting": sum(
            v.status == VehicleStatus.WAITING for v in env.vehicles
        ),
        "distance": sum(v.distance_travelled for v in env.vehicles),
        "blocked_steps": sum(v.blocked_steps for v in env.vehicles),
        "steps": env.simulation_step,
    }


def evaluate_policy(agent, config, episodes=10, max_steps=1000):
    manager = ActionManager(config.parking_area_count)
    results = []

    for episode in range(episodes):
        episode_config = replace(
            config, random_seed=config.random_seed + episode
        )
        env = ParkingEnvironment(episode_config)

        manager.collect_decisions(env, agent, deterministic=True)
        results.append(_finish_simulation(env, max_steps))

    return _average(results)


def evaluate_nearest_baseline(config, episodes=10, max_steps=1000):
    results = []

    for episode in range(episodes):
        episode_config = replace(
            config, random_seed=config.random_seed + episode
        )
        env = ParkingEnvironment(episode_config)

        for vehicle in env.vehicles:
            if vehicle.status in (
                VehicleStatus.IDLE, VehicleStatus.WAITING
            ):
                env.assign_parking_target(vehicle.vehicle_id)

        results.append(_finish_simulation(env, max_steps))

    return _average(results)


def _average(results):
    if not results:
        return {
            "parked": 0.0, "waiting": 0.0, "distance": 0.0,
            "blocked_steps": 0.0, "steps": 0.0,
        }

    keys = results[0].keys()
    return {
        key: sum(item[key] for item in results) / len(results)
        for key in keys
    }
