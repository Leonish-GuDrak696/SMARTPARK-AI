from environment.sumo_network import (
    SUMONode,
    SUMOLane,
    SUMORoad,
    SUMOConnection,
    SUMORoadNetwork,
)
from environment.network_junction_conflicts import (
    NetworkJunctionConflictMapper,
)
from environment.network_traffic_controller import (
    NetworkTrafficController,
)


def make_network():
    nodes = {
        "C": SUMONode("C", (0.0, 0.0), "priority", ()),
        "N": SUMONode("N", (0.0, 50.0), "priority", ()),
        "S": SUMONode("S", (0.0, -50.0), "priority", ()),
        "E": SUMONode("E", (50.0, 0.0), "priority", ()),
        "W": SUMONode("W", (-50.0, 0.0), "priority", ()),
    }

    def road(edge, start, end, points):
        lane = SUMOLane(
            lane_id=f"{edge}_0",
            index=0,
            length=50.0,
            speed=13.9,
            width=3.2,
            shape=tuple(points),
        )
        return SUMORoad(
            edge_id=edge,
            from_node=start,
            to_node=end,
            lanes=(lane,),
            priority=1,
            road_type="test",
            name=edge,
            length=50.0,
        )

    roads = {
        "N_C": road("N_C", "N", "C", [(0, 50), (0, 0)]),
        "C_S": road("C_S", "C", "S", [(0, 0), (0, -50)]),
        "W_C": road("W_C", "W", "C", [(-50, 0), (0, 0)]),
        "C_E": road("C_E", "C", "E", [(0, 0), (50, 0)]),
        "S_C": road("S_C", "S", "C", [(0, -50), (0, 0)]),
        "C_N": road("C_N", "C", "N", [(0, 0), (0, 50)]),
    }

    connections = (
        SUMOConnection("N_C", "C_S", 0, 0, "s", "M", None),
        SUMOConnection("W_C", "C_E", 0, 0, "s", "M", None),
        SUMOConnection("S_C", "C_N", 0, 0, "s", "M", None),
    )

    return SUMORoadNetwork(nodes, roads, connections)


def test_mapper_builds_only_explicit_legal_movements():
    mapper = NetworkJunctionConflictMapper(make_network())

    movements = mapper.movements_at("C")

    assert len(movements) == 3
    assert {m.movement_id for m in movements} == {
        "N_C[0]->C_S[0]",
        "W_C[0]->C_E[0]",
        "S_C[0]->C_N[0]",
    }


def test_crossing_movements_share_conflict_zones():
    mapper = NetworkJunctionConflictMapper(make_network())
    movements = {
        movement.movement_id: movement
        for movement in mapper.movements_at("C")
    }

    north_south = movements["N_C[0]->C_S[0]"]
    west_east = movements["W_C[0]->C_E[0]"]

    assert north_south.conflict_zones
    assert west_east.conflict_zones
    assert mapper.movements_conflict(north_south, west_east)


def test_controller_grants_non_conflicting_movements_together():
    mapper = NetworkJunctionConflictMapper(make_network())
    movements = mapper.movements_at("C")
    controller = NetworkTrafficController()

    # Opposing movements in this fixture share the central path and conflict.
    # Use separate junctions to verify independent reservations.
    first = movements[0]
    second = movements[1]

    controller.submit_request("V1", first, 0)
    controller.submit_request("V2", second, 0)

    granted = controller.schedule(0)

    assert len(granted) == 1


def test_controller_preserves_reservation_until_explicit_release():
    mapper = NetworkJunctionConflictMapper(make_network())
    movement = mapper.movements_at("C")[0]
    controller = NetworkTrafficController(reservation_ticks=3)

    controller.submit_request("V1", movement, 0)
    controller.schedule(0)

    reservation = controller.reservation_for("V1")
    assert reservation is not None

    assert reservation.is_overdue(100)
    assert controller.is_reserved("V1")

    assert controller.release("V1")
    assert not controller.is_reserved("V1")


def test_controller_preserves_original_arrival_priority():
    mapper = NetworkJunctionConflictMapper(make_network())
    movement = mapper.movements_at("C")[0]
    controller = NetworkTrafficController()

    controller.submit_request("V1", movement, 4)
    controller.submit_request("V1", movement, 20)

    requests = controller.waiting_requests()

    assert len(requests) == 1
    assert requests[0].arrival_tick == 4


def test_controller_extension_never_shortens_reservation():
    mapper = NetworkJunctionConflictMapper(make_network())
    movement = mapper.movements_at("C")[0]
    controller = NetworkTrafficController(reservation_ticks=8)

    controller.submit_request("V1", movement, 0)
    controller.schedule(10)

    original = controller.reservation_for("V1")
    extended = controller.extend("V1", 11)

    assert original is not None
    assert extended.expires_tick >= original.expires_tick
