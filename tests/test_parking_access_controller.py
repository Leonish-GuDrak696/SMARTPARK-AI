from environment.parking_access_controller import ParkingAccessController


def test_earlier_arrival_gets_access_first():
    controller = ParkingAccessController(random_seed=42)
    controller.request_access("PA001", "AV002", 8)
    controller.request_access("PA001", "AV001", 3)

    granted = controller.schedule(10)

    assert len(granted) == 1
    assert granted[0].vehicle_id == "AV001"


def test_same_tick_tie_is_reproducible():
    def run_once():
        controller = ParkingAccessController(random_seed=123)
        for vehicle_id in ("AV001", "AV002", "AV003", "AV004"):
            controller.request_access("PA001", vehicle_id, 5)
        return controller.schedule(6)[0].vehicle_id

    assert run_once() == run_once()


def test_only_one_vehicle_owns_an_area_at_a_time():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 1)
    controller.request_access("PA001", "AV002", 2)

    first = controller.schedule(3)
    second = controller.schedule(4)

    assert len(first) == 1
    assert second == []
    assert controller.is_authorized("PA001", first[0].vehicle_id)


def test_next_vehicle_gets_turn_after_explicit_release():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 1)
    controller.request_access("PA001", "AV002", 2)

    first = controller.schedule(3)[0]
    assert controller.release("PA001", first.vehicle_id)

    second = controller.schedule(4)
    assert len(second) == 1
    assert second[0].vehicle_id == "AV002"


def test_different_areas_can_operate_in_parallel():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 1)
    controller.request_access("PA002", "AV002", 1)

    granted = controller.schedule(2)

    assert {item.area_id for item in granted} == {"PA001", "PA002"}
    assert {item.vehicle_id for item in granted} == {"AV001", "AV002"}


def test_repeated_request_does_not_change_first_arrival():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 2)
    controller.request_access("PA001", "AV002", 3)
    controller.request_access("PA001", "AV001", 99)

    requests = controller.waiting_requests("PA001")
    first = next(item for item in requests if item.vehicle_id == "AV001")
    assert first.arrival_tick == 2


def test_wrong_vehicle_cannot_release_reservation():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 1)
    controller.schedule(2)

    assert not controller.release("PA001", "AV999")
    assert controller.is_authorized("PA001", "AV001")


def test_reservation_does_not_expire_automatically():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 1)
    controller.schedule(2)

    controller.schedule(10000)

    assert controller.is_authorized("PA001", "AV001")


def test_vehicle_cannot_queue_for_two_areas():
    controller = ParkingAccessController()
    assert controller.request_access("PA001", "AV001", 1)
    assert not controller.request_access("PA002", "AV001", 2)


def test_reset_clears_queues_and_reservations():
    controller = ParkingAccessController()
    controller.request_access("PA001", "AV001", 1)
    controller.schedule(2)
    controller.reset()

    assert controller.active_reservations() == ()
    assert controller.waiting_requests() == ()
