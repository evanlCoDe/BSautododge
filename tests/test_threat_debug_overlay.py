import unittest
from types import SimpleNamespace

import numpy as np

from tracking.threat_debug_overlay import (
    THREAT_RED,
    draw_threat_status_overlay,
    format_threat_debug,
)
from tracking.threat_geometry import assess_threat


def make_track(track_id, start, end, *, confirmed=True):
    return SimpleNamespace(
        track_id=track_id,
        center=start,
        predicted_point=end,
        confirmed=confirmed,
        missed=0,
    )


class ThreatDebugOverlayTests(unittest.TestCase):
    def test_debug_panel_explains_threat_and_no_threat_decisions(self):
        player_box = (50, 50, 30, 30)
        threat = make_track(1, (0, 65), (120, 65))
        clear_path = make_track(2, (0, 35), (120, 35))
        candidate = make_track(3, (20, 20), (35, 20), confirmed=False)
        assessments = [
            assess_threat(threat, player_box),
            assess_threat(clear_path, player_box),
        ]

        debug = format_threat_debug(
            42,
            player_box,
            "detected",
            assessments,
            [threat, clear_path, candidate],
        )

        self.assertIn("Frame 000042", debug)
        self.assertIn("prediction horizon=1.80s (4x)", debug)
        self.assertIn(
            "B1: THREAT | current=(0, 65) | predicted=(120, 65) | distance=0.0px",
            debug,
        )
        self.assertIn("reason: predicted path intersects player box", debug)
        self.assertIn("B2: NO THREAT", debug)
        self.assertIn("distance=15.0px", debug)
        self.assertIn(
            "C3 at (20, 20): NOT ASSESSED "
            "(unconfirmed candidate; no reliable path)",
            debug,
        )

    def test_missing_player_box_is_visible_as_unknown(self):
        track = make_track(7, (0, 65), (120, 65))
        assessment = assess_threat(
            track,
            None,
            player_box_source="missing",
        )
        debug = format_threat_debug(
            3,
            None,
            "missing",
            [assessment],
            [track],
        )

        self.assertIn("Player box: unavailable", debug)
        self.assertIn("UNAVAILABLE", debug)
        self.assertIn(
            "B7: UNKNOWN | current=(0, 65) | predicted=(120, 65) "
            "| distance=unavailable",
            debug,
        )
        self.assertIn("player box unavailable", debug)

    def test_stale_player_box_is_flagged_on_visual_safety_margin(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        track = make_track(1, (0, 65), (120, 65))
        assessment = assess_threat(
            track,
            (50, 50, 30, 30),
            player_box_source="stale",
        )

        draw_threat_status_overlay(
            frame,
            (50, 50, 30, 30),
            "stale",
            [assessment],
        )

        self.assertTrue(np.array_equal(frame[40, 40], THREAT_RED))
        self.assertIn("assessment uncertain", assessment.reason)


if __name__ == "__main__":
    unittest.main()
