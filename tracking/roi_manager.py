import math
import time

from tracking.projectile_tracker import ProjectileTrack
from tracking.roi_detector import RoiDetector


class ROIManager:
    def __init__(self):
        self.detector = RoiDetector()
        self.trackers = []
        self._next_track_id = 1
        self.motion_candidate_count = 0
        self.projectile_candidate_count = 0

    def update(self, frame, timestamp=None):
        timestamp = time.monotonic() if timestamp is None else timestamp
        motion_regions = self.detector.detect(frame)
        detections = self.detector.detect_projectile_candidates(frame)
        self.motion_candidate_count = len(motion_regions)
        self.projectile_candidate_count = len(detections)
        unmatched_tracks = set(range(len(self.trackers)))
        assignments = []

        for roi, center in detections:
            nearest_index = None
            nearest_distance = float("inf")
            for index in unmatched_tracks:
                track = self.trackers[index]
                elapsed = max(timestamp - track.last_seen, 0.001)
                speed = math.hypot(*track.velocity)
                distance_limit = min(70.0, 20.0 + speed * elapsed * 1.5)
                expected = (
                    track.center[0] + track.velocity[0] * elapsed,
                    track.center[1] + track.velocity[1] * elapsed,
                )
                distance = math.hypot(center[0] - expected[0], center[1] - expected[1])
                if distance < distance_limit and distance < nearest_distance:
                    nearest_index = index
                    nearest_distance = distance

            if nearest_index is None:
                assignments.append((None, roi, center))
            else:
                unmatched_tracks.remove(nearest_index)
                assignments.append((nearest_index, roi, center))

        updated_tracks = []
        for index, roi, center in assignments:
            if index is None:
                updated_tracks.append(
                    ProjectileTrack(
                        roi,
                        timestamp,
                        self._next_track_id,
                        center=center,
                    )
                )
                self._next_track_id += 1
            else:
                track = self.trackers[index]
                track.update(roi, timestamp, center=center)
                updated_tracks.append(track)

        for index in unmatched_tracks:
            track = self.trackers[index]
            track.mark_missed()
            if track.missed <= 3:
                updated_tracks.append(track)

        self.trackers = updated_tracks
        return [
            track.roi
            for track in self.trackers
            if track.missed == 0
        ]
