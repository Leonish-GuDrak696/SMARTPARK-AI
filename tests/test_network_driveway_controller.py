from environment.network_driveway_controller import NetworkDrivewayController


def test_driveway_grants_one_direction_and_drains_before_switching():
    controller = NetworkDrivewayController()

    controller.submit_request("A_IN", "lot_1", "inbound", 1)
    controller.submit_request("B_OUT", "lot_1", "outbound", 1)

    granted = controller.schedule(1)
    assert granted == ("A_IN",)
    assert controller.is_reserved("A_IN")
    assert not controller.is_reserved("B_OUT")

    # A same-direction follower cannot extend the convoy after an opposing
    # vehicle has queued.
    controller.submit_request("C_IN", "lot_1", "inbound", 2)
    assert controller.schedule(2) == ()
    assert not controller.is_reserved("C_IN")

    controller.release("A_IN")
    assert controller.schedule(3) == ("B_OUT",)
    assert controller.is_reserved("B_OUT")
    assert not controller.is_reserved("C_IN")

    controller.release("B_OUT")
    assert controller.schedule(4) == ("C_IN",)
    controller.validate()


def test_different_driveways_can_be_reserved_independently():
    controller = NetworkDrivewayController()
    controller.submit_request("A", "lot_1", "inbound", 1)
    controller.submit_request("B", "lot_2", "outbound", 1)

    assert set(controller.schedule(1)) == {"A", "B"}
    assert controller.direction_for("A") == "inbound"
    assert controller.direction_for("B") == "outbound"
    controller.validate()
