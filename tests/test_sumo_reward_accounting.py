from types import SimpleNamespace

from agents.sumo_action_manager import SUMOActionManager


def make_vehicle(status, arrival_tick=0, blocked=0, waiting=0, distance=0):
    return SimpleNamespace(
        status=SimpleNamespace(value=status),
        arrival=SimpleNamespace(arrival_tick=arrival_tick),
        blocked_ticks=blocked,
        waiting_ticks=waiting,
        distance_travelled=distance,
    )


def make_env(vehicles, tick=100):
    return SimpleNamespace(vehicles=vehicles, tick=tick)


def make_manager(records):
    manager = SUMOActionManager.__new__(SUMOActionManager)
    manager.records = records
    return manager


def make_record(vehicle_id, wait=False):
    return {
        "vehicle_id": vehicle_id,
        "observation": [0.0],
        "global_state": [0.0],
        "action_mask": [True],
        "action": 0,
        "log_probability": 0.0,
        "value": 0.0,
        "wait_action": wait,
    }


def test_every_vehicle_is_audited_but_only_real_decisions_get_rewards():
    manager = make_manager([make_record("decided")])
    env = make_env({
        "decided": make_vehicle("departed"),
        "never_decided": make_vehicle("queued"),
    })

    result = manager.episode_accounting(env)

    assert len(result["vehicles"]) == 2
    assert result["vehicles"]["never_decided"]["decision_count"] == 0
    assert result["vehicles"]["never_decided"]["has_policy_decision"] is False
    assert result["summary"]["without_decisions"] == 1
    assert len(result["decision_rewards"]) == len(manager.records) == 1


def test_parked_vehicle_is_not_rewarded_as_completed():
    manager = make_manager([make_record("parked")])
    result = manager.episode_accounting(
        make_env({"parked": make_vehicle("parked")})
    )

    vehicle = result["vehicles"]["parked"]
    assert vehicle["completed"] is False
    assert vehicle["reward_components"]["completion"] == -4.0
    assert vehicle["total_reward"] < 0.0


def test_only_departed_counts_as_completed():
    manager = make_manager([])
    env = make_env({
        "departed": make_vehicle("departed"),
        "parked": make_vehicle("parked"),
        "inbound": make_vehicle("inbound"),
        "outbound": make_vehicle("outbound"),
        "queued": make_vehicle("queued"),
        "rejected": make_vehicle("rejected"),
    })

    result = manager.episode_accounting(env)
    summary = result["summary"]

    assert summary["completed"] == 1
    assert summary["incomplete"] == 4
    assert summary["rejected"] == 1
    assert summary["vehicles"] == 6
    assert summary["completion_rate"] == 1 / 6


def test_rejected_vehicle_is_not_charged_movement_penalties():
    manager = make_manager([])
    result = manager.episode_accounting(
        make_env({
            "rejected": make_vehicle(
                "rejected", blocked=500, waiting=800, distance=9000
            )
        })
    )

    components = result["vehicles"]["rejected"]["reward_components"]
    assert components["completion"] == 0.0
    assert components["safety"] == 0.0
    assert components["congestion"] == 0.0
    assert components["elapsed"] == 0.0
    assert components["distance"] == 0.0


def test_wait_penalty_applies_only_to_actual_wait_decision():
    manager = make_manager([
        make_record("v", wait=True),
        make_record("v", wait=False),
    ])
    result = manager.episode_accounting(
        make_env({"v": make_vehicle("departed")})
    )

    assert len(result["decision_rewards"]) == 2
    assert abs(
        result["decision_rewards"][0]
        - result["decision_rewards"][1] + 0.05
    ) < 1e-9
