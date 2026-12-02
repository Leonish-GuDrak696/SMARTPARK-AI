import unittest

from environment.traffic_controller import (
    RuleBasedTrafficController,
    TrafficRequest,
)


class TestRuleBasedTrafficController(unittest.TestCase):

    def setUp(self):
        self.controller = RuleBasedTrafficController(reservation_ticks=8)
        self.node = (2, 2)

    def request(self, vehicle, direction, tick, zones=("centre",), movement="straight"):
        return TrafficRequest(
            vehicle_id=vehicle,
            intersection=self.node,
            approach=direction,
            arrival_tick=tick,
            conflict_zones=frozenset(zones),
            movement=movement,
        )

    def test_first_arrival_wins(self):
        self.controller.submit_request(self.request("late", "N", 5))
        self.controller.submit_request(self.request("early", "W", 2))

        granted = self.controller.schedule(6)

        self.assertEqual([r.vehicle_id for r in granted], ["early"])

    def test_simultaneous_arrival_uses_north_east_south_west(self):
        for direction in ("W", "S", "E", "N"):
            self.controller.submit_request(
                self.request(direction, direction, 10)
            )

        granted = self.controller.schedule(10)

        self.assertEqual(
            [r.vehicle_id for r in granted],
            ["N"],
        )

    def test_competing_directions_wait_even_when_zones_do_not_overlap(self):
        self.controller.submit_request(
            self.request("north", "N", 1, zones=("north-east",))
        )
        self.controller.submit_request(
            self.request("south", "S", 1, zones=("south-west",))
        )

        granted = self.controller.schedule(1)

        self.assertEqual([r.vehicle_id for r in granted], ["north"])
        self.assertTrue(self.controller.is_waiting("south"))

    def test_conflicting_movements_cannot_both_be_granted(self):
        self.controller.submit_request(
            self.request("north", "N", 1, zones=("centre",))
        )
        self.controller.submit_request(
            self.request("east", "E", 1, zones=("centre",))
        )

        granted = self.controller.schedule(1)

        self.assertEqual(len(granted), 1)
        self.assertEqual(granted[0].vehicle_id, "north")
        self.assertTrue(self.controller.is_waiting("east"))

    def test_eight_tick_reservation_window(self):
        self.controller.submit_request(self.request("AV001", "N", 0))

        granted = self.controller.schedule(0)

        self.assertEqual(len(granted), 1)
        self.assertEqual(granted[0].granted_tick, 0)
        self.assertEqual(granted[0].expires_tick, 8)

    def test_reservation_is_not_silently_released_after_window(self):
        self.controller.submit_request(self.request("AV001", "N", 0))
        self.controller.schedule(0)

        self.controller.submit_request(self.request("AV002", "E", 1))
        granted = self.controller.schedule(100)

        self.assertEqual(granted, [])
        self.assertTrue(self.controller.is_reserved("AV001"))
        self.assertTrue(self.controller.is_waiting("AV002"))

    def test_release_allows_waiting_conflicting_vehicle_to_proceed(self):
        self.controller.submit_request(self.request("AV001", "N", 0))
        self.controller.schedule(0)

        self.controller.submit_request(self.request("AV002", "E", 1))
        self.controller.schedule(1)

        self.assertTrue(self.controller.release("AV001"))

        granted = self.controller.schedule(11)

        self.assertEqual([r.vehicle_id for r in granted], ["AV002"])

    def test_extension_preserves_reservation_and_updates_deadline(self):
        self.controller.submit_request(self.request("AV001", "N", 0))
        self.controller.schedule(0)

        self.assertTrue(self.controller.extend("AV001", 12))

        reservation = self.controller.reservation_for("AV001")
        self.assertEqual(reservation.granted_tick, 0)
        self.assertEqual(reservation.expires_tick, 20)

    def test_repeated_request_preserves_original_arrival_tick(self):
        self.controller.submit_request(self.request("AV001", "W", 2))
        self.controller.submit_request(self.request("AV001", "W", 9))

        pending = self.controller.waiting_requests()

        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0].arrival_tick, 2)

    def test_same_conflict_zone_at_different_intersections_is_independent(self):
        self.controller.submit_request(self.request("AV001", "N", 0))

        other = TrafficRequest(
            vehicle_id="AV002",
            intersection=(3, 3),
            approach="N",
            arrival_tick=0,
            conflict_zones=frozenset(("centre",)),
        )
        self.controller.submit_request(other)

        granted = self.controller.schedule(0)

        self.assertEqual(len(granted), 2)

    def test_invalid_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            self.request("AV001", "X", 0)

    def test_empty_conflict_zone_is_rejected(self):
        with self.assertRaises(ValueError):
            self.request("AV001", "N", 0, zones=())

    def test_invalid_reservation_duration_is_rejected(self):
        with self.assertRaises(ValueError):
            RuleBasedTrafficController(reservation_ticks=0)

    def test_cancel_waiting_request(self):
        self.controller.submit_request(self.request("AV001", "N", 0))

        self.assertTrue(self.controller.cancel_request("AV001"))
        self.assertFalse(self.controller.is_waiting("AV001"))

    def test_reset_clears_requests_and_reservations(self):
        self.controller.submit_request(self.request("AV001", "N", 0))
        self.controller.schedule(0)

        self.controller.submit_request(self.request("AV002", "E", 1))
        self.controller.reset()

        self.assertEqual(self.controller.active_reservations(), ())
        self.assertEqual(self.controller.waiting_requests(), ())


    def test_completed_passage_resets_ten_tick_inactivity_window(self):
        self.controller.submit_request(self.request("north", "N", 0))
        self.controller.submit_request(self.request("east", "E", 0))
        self.controller.schedule(0)
        self.controller.record_passage(self.node, "N", 8)
        self.controller.release("north")

        self.assertEqual(self.controller.schedule(17), [])
        granted = self.controller.schedule(18)
        self.assertEqual([item.vehicle_id for item in granted], ["east"])

    def test_maximum_phase_duration_is_one_hundred_ticks(self):
        self.controller.submit_request(self.request("north", "N", 0))
        self.controller.submit_request(self.request("east", "E", 0))
        self.controller.schedule(0)
        self.controller.record_passage(self.node, "N", 90)
        self.controller.release("north")

        granted = self.controller.schedule(100)
        self.assertEqual([item.vehicle_id for item in granted], ["east"])

    def test_directional_phases_are_independent_per_intersection(self):
        self.controller.submit_request(self.request("north-a", "N", 0))
        self.controller.submit_request(self.request("east-a", "E", 0))
        self.controller.submit_request(TrafficRequest(
            vehicle_id="north-b", intersection=(3, 3), approach="N",
            arrival_tick=0, conflict_zones=frozenset(("centre",)),
        ))
        self.controller.submit_request(TrafficRequest(
            vehicle_id="east-b", intersection=(3, 3), approach="E",
            arrival_tick=0, conflict_zones=frozenset(("centre",)),
        ))

        granted = self.controller.schedule(0)
        self.assertEqual(
            {item.vehicle_id for item in granted},
            {"north-a", "north-b"},
        )



if __name__ == "__main__":
    unittest.main()
