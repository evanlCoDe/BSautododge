import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from tracking.bullet_debug_overlay import (
    AMBER,
    BLUE,
    RED,
    draw_bullet_debug_overlay,
    format_bullet_debug,
)
from tracking.roi_manager import ROIManager


def make_track(
    track_id,
    roi,
    *,
    hits=1,
    missed=0,
    velocity=(0.0, 0.0),
    predicted_point=None,
    confirmed=False,
):
    x, y, width, height = roi
    return SimpleNamespace(
        track_id=track_id,
        roi=roi,
        center=(x + width / 2, y + height / 2),
        hits=hits,
        missed=missed,
        velocity=velocity,
        predicted_point=predicted_point,
        confirmed=confirmed,
        history=[None] * hits,
        CONFIRMATION_OBSERVATIONS=4,
    )


class BulletDebugOverlayTests(unittest.TestCase):
    @staticmethod
    def draw_bullet(frame, center, size=(8, 16)):
        width, height = size
        x, y = center
        cv2.rectangle(
            frame,
            (x - width // 2, y - height // 2),
            (x + width // 2, y + height // 2),
            (200, 0, 180),
            -1,
        )

    def test_non_projectile_motion_remains_in_raw_mask_but_is_not_tracked(self):
        manager = ROIManager()

        for frame_index in range(3):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            x = 20 + frame_index * 8
            cv2.rectangle(frame, (x, 50), (x + 9, 59), (255, 255, 255), -1)
            manager.update(frame, timestamp=frame_index / 30)

        self.assertGreater(cv2.countNonZero(manager.detector.motion_img), 0)
        self.assertEqual(cv2.countNonZero(manager.detector.binary_img), 0)
        self.assertEqual(manager.trackers, [])

    def test_large_moving_magenta_effect_is_filtered_before_tracking(self):
        manager = ROIManager()

        for frame_index in range(5):
            frame = np.zeros((120, 180, 3), dtype=np.uint8)
            x = 20 + frame_index * 4
            cv2.rectangle(frame, (x, 30), (x + 80, 50), (200, 0, 180), -1)
            manager.update(frame, timestamp=frame_index / 30)

        self.assertGreater(cv2.countNonZero(manager.detector.motion_img), 0)
        self.assertEqual(manager.projectile_candidate_count, 0)
        self.assertEqual(manager.trackers, [])

    def test_multiple_projectile_candidates_confirm_with_separate_ids(self):
        manager = ROIManager()
        observed_ids = []

        for frame_index in range(5):
            frame = np.zeros((200, 220, 3), dtype=np.uint8)
            self.draw_bullet(frame, (30 + frame_index * 10, 50))
            self.draw_bullet(frame, (180 - frame_index * 10, 150))
            manager.update(frame, timestamp=frame_index / 30)
            if frame_index == 4:
                observed_ids = [
                    (track.track_id, track.confirmed)
                    for track in manager.trackers
                    if track.missed == 0
                ]

        self.assertEqual(observed_ids, [(1, True), (2, True)])
        self.assertTrue(
            all(track.predicted_point is not None for track in manager.trackers)
        )

    def test_draws_separate_transparent_blue_boxes_for_current_detections(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        tracks = [
            make_track(1, (10, 20, 12, 12), confirmed=True),
            make_track(2, (80, 50, 12, 12), confirmed=True),
        ]

        draw_bullet_debug_overlay(frame, tracks)

        self.assertTrue(np.array_equal(frame[20, 15], BLUE))
        self.assertTrue(np.array_equal(frame[50, 85], BLUE))
        self.assertTrue(np.array_equal(frame[25, 15], np.zeros(3, dtype=np.uint8)))

    def test_only_draws_prediction_for_tracks_with_two_observations(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        warming = make_track(1, (10, 20, 12, 12))
        ready = make_track(
            2,
            (80, 50, 12, 12),
            hits=2,
            velocity=(60.0, 0.0),
            predicted_point=(130, 56),
            confirmed=True,
        )

        draw_bullet_debug_overlay(frame, [warming, ready])

        self.assertTrue(np.array_equal(frame[56, 110], RED))
        self.assertFalse(np.array_equal(frame[25, 40], RED))

    def test_missed_track_keeps_history_but_does_not_leave_a_blue_box(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        missed = make_track(
            3,
            (30, 30, 12, 12),
            hits=2,
            missed=1,
            velocity=(20.0, 0.0),
            predicted_point=None,
            confirmed=False,
        )

        draw_bullet_debug_overlay(frame, [missed])
        debug = format_bullet_debug([missed])

        self.assertFalse(np.array_equal(frame[30, 35], BLUE))
        self.assertIn("Confirmed bullets: 0 | Color-motion candidates: 0 | Active tracks: 1", debug)
        self.assertIn("C3 [candidate]: center=(36, 36)", debug)
        self.assertIn("prediction=waiting (2/4 observations)", debug)
        self.assertIn("missed=1", debug)

    def test_debug_panel_reports_velocity_and_prediction_readiness(self):
        warming = make_track(1, (10, 20, 12, 12))
        ready = make_track(
            2,
            (80, 50, 12, 12),
            hits=2,
            velocity=(30.0, -40.0),
            predicted_point=(120, 10),
            confirmed=True,
        )

        debug = format_bullet_debug([warming, ready], 1, 12)

        self.assertIn(
            "Confirmed bullets: 1 | Color-motion candidates: 1 | Active tracks: 2",
            debug,
        )
        self.assertIn("Raw motion regions: 12", debug)
        self.assertIn("C1 [candidate]: center=(16, 26)", debug)
        self.assertIn("prediction=waiting (1/4 observations)", debug)
        self.assertIn("B2 [confirmed]: center=(86, 56)", debug)
        self.assertIn("dir=(+30, -40) px/s speed=50 px/s; prediction=ready", debug)

    def test_uncertain_candidate_uses_amber_and_has_no_prediction(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        candidate = make_track(7, (30, 30, 10, 20))

        draw_bullet_debug_overlay(frame, [candidate])

        self.assertTrue(np.array_equal(frame[30, 35], AMBER))
        self.assertFalse(np.any(np.all(frame == RED, axis=2)))


if __name__ == "__main__":
    unittest.main()
