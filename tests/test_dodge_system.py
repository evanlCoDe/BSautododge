import unittest

import cv2
import numpy as np

from control.dodge_executor import DodgeExecutor
from control.keyboard_events import KeyboardEvents
from tracking.dodge_planner import DodgePlanner
from tracking.player_tracker import PlayerTracker
from tracking.projectile_tracker import ProjectileTrack
from tracking.roi_detector import RoiDetector
from tracking.roi_manager import ROIManager
from tracking.threat_geometry import (
    assess_threat,
    intersecting_threats,
    segment_distance_to_box,
    segment_intersects_box,
)


class FakeKeyboardController:
    def __init__(self):
        self.pressed = []
        self.released = []

    def press(self, key):
        self.pressed.append(key)

    def release(self, key):
        self.released.append(key)


class FakeThreat:
    def __init__(self, track_id, start, end):
        self.track_id = track_id
        self.center = start
        self.predicted_point = end
        self.velocity = ((end[0] - start[0]) * 4, (end[1] - start[1]) * 4)


class FixedPlanner:
    def __init__(self, direction="right", duration=0.7):
        self.direction = direction
        self.duration = duration
        self.calls = 0

    def plan_dodge(self, player_position, threats, frame_shape, player_box=None):
        self.calls += 1
        return self.direction, self.duration


def draw_player(frame, center=(100, 100), health_bar=True):
    cv2.circle(frame, center, 15, (0, 255, 0), 3)
    if health_bar:
        x, y = center
        cv2.rectangle(frame, (x - 13, y - 28), (x + 13, y - 24), (0, 255, 0), -1)


class DodgeSystemTests(unittest.TestCase):
    def test_line_intersecting_player_box_triggers_geometry(self):
        box = (50, 50, 30, 30)
        self.assertTrue(segment_intersects_box((0, 65), (120, 65), box))

    def test_line_within_safety_margin_triggers_geometry(self):
        box = (50, 50, 30, 30)
        self.assertTrue(segment_intersects_box((0, 43), (120, 43), box, margin=10))

    def test_line_outside_safety_margin_does_not_trigger(self):
        box = (50, 50, 30, 30)
        self.assertFalse(segment_intersects_box((0, 35), (120, 35), box, margin=10))

    def test_threat_assessment_reports_distance_and_matches_existing_margin(self):
        box = (50, 50, 30, 30)
        crossing = FakeThreat(1, (0, 65), (120, 65))
        nearby = FakeThreat(2, (0, 43), (120, 43))
        distant = FakeThreat(3, (0, 35), (120, 35))

        crossing_result = assess_threat(crossing, box, margin=10)
        nearby_result = assess_threat(nearby, box, margin=10)
        distant_result = assess_threat(distant, box, margin=10)

        self.assertTrue(crossing_result.is_threat)
        self.assertEqual(crossing_result.distance, 0)
        self.assertIn("intersects player box", crossing_result.reason)
        self.assertTrue(nearby_result.is_threat)
        self.assertEqual(nearby_result.distance, 7)
        self.assertIn("within 10px", nearby_result.reason)
        self.assertFalse(distant_result.is_threat)
        self.assertEqual(distant_result.distance, 15)
        self.assertIn("outside 10px", distant_result.reason)
        self.assertEqual(
            segment_distance_to_box(nearby.center, nearby.predicted_point, box),
            nearby_result.distance,
        )

    def test_threat_assessment_marks_missing_or_stale_player_box(self):
        track = FakeThreat(7, (0, 65), (120, 65))

        missing = assess_threat(
            track,
            None,
            margin=10,
            player_box_source="missing",
        )
        stale = assess_threat(
            track,
            (50, 50, 30, 30),
            margin=10,
            player_box_source="stale",
        )

        self.assertIsNone(missing.is_threat)
        self.assertIsNone(missing.distance)
        self.assertIn("player box unavailable", missing.reason)
        self.assertTrue(stale.is_threat)
        self.assertIn("stale", stale.reason)
        self.assertIn("assessment uncertain", stale.reason)

    def test_non_intersecting_line_does_not_start_the_executor(self):
        keyboard = KeyboardEvents.__new__(KeyboardEvents)
        keyboard._controller = FakeKeyboardController()
        keyboard._held_keys = set()
        planner = FixedPlanner()
        executor = DodgeExecutor(keyboard, planner)
        box = (90, 90, 20, 20)
        background_line = FakeThreat(1, (0, 50), (200, 50))

        threats = intersecting_threats(box, [background_line], margin=10)
        movement = executor.update(
            1.0,
            (100, 100),
            threats,
            (240, 240, 3),
            box,
            [background_line],
        )

        self.assertEqual(threats, [])
        self.assertEqual(movement, "resting")
        self.assertIsNone(executor.active_dodge)
        self.assertEqual(planner.calls, 0)

    def test_yellow_tracker_finds_circle_and_health_bar_and_draws_box(self):
        frame = np.zeros((180, 220, 3), dtype=np.uint8)
        draw_player(frame)
        tracker = PlayerTracker()

        position = tracker.update(frame)
        tracker.draw(frame)

        self.assertEqual(position, (100, 100))
        self.assertEqual(tracker.tracking_source, "detected")
        x, y, width, height = tracker.last_box
        self.assertEqual((width, height), (60, 60))
        self.assertTrue(np.array_equal(frame[y, x], np.array([0, 255, 255])))

    def test_yellow_tracker_tracks_marker_when_health_bar_disappears(self):
        tracker = PlayerTracker()
        first = np.zeros((180, 220, 3), dtype=np.uint8)
        draw_player(first)
        tracker.update(first)

        second = np.zeros_like(first)
        draw_player(second, center=(108, 100), health_bar=False)
        position = tracker.update(second)

        self.assertEqual(tracker.tracking_source, "template")
        self.assertAlmostEqual(position[0], 108, delta=3)

    def test_multiple_line_threats_choose_a_clear_direction_when_available(self):
        planner = DodgePlanner()
        box = (90, 90, 20, 20)
        position = (100, 100)
        threats = [
            FakeThreat(1, (0, 100), (200, 100)),
            FakeThreat(2, (100, 220), (100, 80)),
        ]

        direction = planner.choose_direction(
            position,
            threats,
            (240, 240, 3),
            player_box=box,
        )
        unit_x, unit_y = planner.DIRECTIONS[direction]
        available = {
            "left": position[0] - planner.boundary_margin,
            "right": 240 - planner.boundary_margin - position[0],
            "forward": position[1] - planner.boundary_margin,
            "backward": 240 - planner.boundary_margin - position[1],
        }[direction]
        distance = min(planner.dodge_distance, available)
        moved_box = (
            box[0] + unit_x * distance,
            box[1] + unit_y * distance,
            box[2],
            box[3],
        )

        self.assertTrue(
            all(
                not segment_intersects_box(
                    threat.center,
                    threat.predicted_point,
                    moved_box,
                    margin=8,
                )
                for threat in threats
            )
        )

    def test_dodge_executor_sends_directional_input_and_does_not_restart(self):
        keyboard = KeyboardEvents.__new__(KeyboardEvents)
        keyboard._controller = FakeKeyboardController()
        keyboard._held_keys = set("wasd")
        planner = FixedPlanner(direction="right", duration=0.7)
        executor = DodgeExecutor(keyboard, planner)
        threat = FakeThreat(1, (20, 100), (130, 100))
        box = (70, 70, 60, 60)
        threats = intersecting_threats(box, [threat])

        executor.update(1.0, (100, 100), threats, (240, 240, 3), box, [threat])
        deadline = executor.active_dodge["until"]
        executor.update(1.1, (100, 100), threats, (240, 240, 3), box, [threat])

        self.assertEqual(keyboard._held_keys, {"d"})
        self.assertEqual(keyboard._controller.pressed, ["d"])
        self.assertEqual(set(keyboard._controller.released), set("wasd"))
        self.assertEqual(planner.calls, 1)
        self.assertEqual(executor.active_dodge["until"], deadline)

    def test_dodge_executor_does_not_repeat_for_a_handled_bullet(self):
        keyboard = KeyboardEvents.__new__(KeyboardEvents)
        keyboard._controller = FakeKeyboardController()
        keyboard._held_keys = set()
        planner = FixedPlanner(direction="right", duration=0.2)
        executor = DodgeExecutor(keyboard, planner)
        first_bullet = FakeThreat(1, (20, 100), (130, 100))
        second_bullet = FakeThreat(2, (30, 100), (140, 100))
        box = (70, 70, 60, 60)

        executor.update(
            1.0,
            (100, 100),
            [first_bullet],
            (240, 240, 3),
            box,
            [first_bullet],
            active_track_ids=[1],
        )
        movement = executor.update(
            1.3,
            (100, 100),
            [first_bullet],
            (240, 240, 3),
            box,
            [first_bullet],
            active_track_ids=[1],
        )

        self.assertEqual(movement, "resting (threat already handled)")
        self.assertEqual(planner.calls, 1)

        executor.update(
            1.4,
            (100, 100),
            [second_bullet],
            (240, 240, 3),
            box,
            [second_bullet],
            active_track_ids=[2],
        )
        self.assertEqual(planner.calls, 2)

    def test_new_threat_interrupts_and_calm_restores_resting_keys(self):
        keyboard = KeyboardEvents.__new__(KeyboardEvents)
        keyboard._controller = FakeKeyboardController()
        keyboard._held_keys = set()
        planner = FixedPlanner(direction="left", duration=0.8)
        executor = DodgeExecutor(keyboard, planner)
        first = FakeThreat(1, (20, 100), (130, 100))
        executor.update(1.0, (100, 100), [first], (240, 240, 3))

        planner.direction = "forward"
        second = FakeThreat(2, (100, 20), (100, 130))
        executor.update(1.1, (100, 100), [first, second], (240, 240, 3))
        self.assertEqual(keyboard._held_keys, {"w"})
        self.assertIn("a", keyboard._controller.released)

        executor.update(1.2, (100, 100), [], (240, 240, 3))
        self.assertEqual(keyboard._held_keys, {"w", "a", "s", "d"})

    def test_confirmed_projectile_prediction_can_hit_the_yellow_box(self):
        manager = ROIManager()
        for frame_index, x in enumerate((45, 60, 75, 90, 105)):
            frame = np.zeros((160, 200, 3), dtype=np.uint8)
            cv2.rectangle(
                frame,
                (x - 4, 96),
                (x + 4, 110),
                (200, 0, 180),
                -1,
            )
            manager.update(frame, timestamp=frame_index / 30)

        player_box = (95, 90, 30, 30)
        predicted_tracks = [
            track
            for track in manager.trackers
            if track.confirmed and track.predicted_point is not None
        ]
        self.assertTrue(predicted_tracks)
        self.assertTrue(
            any(
                segment_intersects_box(
                    track.center,
                    track.predicted_point,
                    player_box,
                )
                for track in predicted_tracks
            )
        )

    def test_confirmed_prediction_uses_four_times_the_original_horizon(self):
        track = ProjectileTrack(
            (0, 0, 10, 20),
            timestamp=0,
            track_id=1,
            center=(0, 0),
        )
        for observation in range(1, 5):
            track.update(
                (0, 0, 10, 20),
                timestamp=observation * 0.05,
                center=(observation * 10, 0),
            )

        self.assertTrue(track.confirmed)
        self.assertEqual(track.center, (40, 0))
        self.assertAlmostEqual(track.velocity[0], 200)
        self.assertAlmostEqual(track.velocity[1], 0)
        self.assertAlmostEqual(track.predicted_point[0], 400, delta=1)
        self.assertAlmostEqual(
            track.predicted_point[0] - track.center[0],
            4 * track.velocity[0] * 0.45,
            delta=1,
        )

    def test_first_confirmed_extended_intersection_starts_dodge_that_frame(self):
        keyboard = KeyboardEvents.__new__(KeyboardEvents)
        keyboard._controller = FakeKeyboardController()
        keyboard._held_keys = set()
        planner = FixedPlanner(direction="right", duration=0.7)
        executor = DodgeExecutor(keyboard, planner)
        player_box = (50, 50, 30, 30)
        track = ProjectileTrack(
            (0, 0, 10, 20),
            timestamp=0,
            track_id=9,
            center=(0, 65),
        )
        first_threat_frame = None

        for frame_index in range(4):
            if frame_index:
                track.update(
                    (0, 0, 10, 20),
                    timestamp=frame_index * 0.05,
                    center=(frame_index * 10, 65),
                )
            threats = (
                intersecting_threats(player_box, [track])
                if track.confirmed
                else []
            )
            executor.update(
                frame_index * 0.05,
                (65, 65),
                threats,
                (160, 200, 3),
                player_box,
                [track] if track.confirmed else [],
                active_track_ids=[track.track_id],
            )
            if threats and first_threat_frame is None:
                first_threat_frame = frame_index
                break

        self.assertEqual(first_threat_frame, 3)
        self.assertEqual(planner.calls, 1)
        self.assertIsNotNone(executor.active_dodge)
        self.assertEqual(keyboard._held_keys, {"d"})

    def test_stationary_screen_produces_no_prediction_line(self):
        manager = ROIManager()
        frame = np.zeros((120, 180, 3), dtype=np.uint8)
        manager.update(frame, timestamp=0)
        manager.update(frame.copy(), timestamp=1 / 30)
        self.assertFalse(any(track.predicted_point is not None for track in manager.trackers))


if __name__ == "__main__":
    unittest.main()
