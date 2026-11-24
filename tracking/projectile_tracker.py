from __future__ import annotations

import math
from typing import Optional, Tuple


Point = Tuple[float, float]
ROI = Tuple[int, int, int, int]


class ProjectileTrack:
    """Track a projectile-colored region and confirm consistent motion."""

    BASE_PREDICTION_HORIZON_SECONDS = 0.45
    PREDICTION_EXTENSION_FACTOR = 4
    PREDICTION_HORIZON_SECONDS = (
        BASE_PREDICTION_HORIZON_SECONDS * PREDICTION_EXTENSION_FACTOR
    )
    CONFIRMATION_OBSERVATIONS = 4
    HISTORY_LIMIT = 8
    MIN_STEP_SPEED = 45

    def __init__(
        self,
        roi: ROI,
        timestamp: float,
        track_id=None,
        center: Optional[Point] = None,
    ) -> None:
        self.track_id = track_id
        self.roi = roi
        self.center = center if center is not None else self._center(roi)
        self.velocity: Point = (0.0, 0.0)
        self.predicted_point = None
        self.hits = 1
        self.missed = 0
        self.confirmed = False
        self.last_seen = timestamp
        self.history = [(timestamp, self.center, (roi[2], roi[3]))]

    @staticmethod
    def _center(roi: ROI) -> Point:
        x, y, width, height = roi
        return (x + width / 2.0, y + height / 2.0)

    def update(
        self,
        roi: ROI,
        timestamp: float,
        center: Optional[Point] = None,
    ) -> None:
        if self.missed:
            self.history.clear()
            self.hits = 0
            self.velocity = (0.0, 0.0)

        new_center = center if center is not None else self._center(roi)
        self.roi = roi
        self.center = new_center
        self.last_seen = timestamp
        self.missed = 0
        self.hits += 1
        self.history.append((timestamp, new_center, (roi[2], roi[3])))
        self.history = self.history[-self.HISTORY_LIMIT:]
        self.confirmed = self._estimate_motion()

        if self.confirmed:
            self.predicted_point = (
                int(new_center[0] + self.velocity[0] * self.PREDICTION_HORIZON_SECONDS),
                int(new_center[1] + self.velocity[1] * self.PREDICTION_HORIZON_SECONDS),
            )
        else:
            self.predicted_point = None

    def mark_missed(self) -> None:
        self.missed += 1
        self.confirmed = False
        self.predicted_point = None
        self.history.clear()
        self.hits = 0

    def _estimate_motion(self) -> bool:
        observations = self.history[-5:]
        if len(observations) < self.CONFIRMATION_OBSERVATIONS:
            return False

        times = [observation[0] for observation in observations]
        points = [observation[1] for observation in observations]
        sizes = [observation[2] for observation in observations]
        elapsed = times[-1] - times[0]
        if elapsed < 0.05 or elapsed > 0.2:
            return False

        displacement_x = points[-1][0] - points[0][0]
        displacement_y = points[-1][1] - points[0][1]
        displacement = math.hypot(displacement_x, displacement_y)
        if displacement < 8:
            return False

        size_values = [max(size) for size in sizes]
        if max(size_values) > 65 or max(size_values) / max(min(size_values), 1) > 2.5:
            return False

        mean_time = sum(times) / len(times)
        mean_x = sum(point[0] for point in points) / len(points)
        mean_y = sum(point[1] for point in points) / len(points)
        time_variance = sum((time - mean_time) ** 2 for time in times)
        if time_variance == 0:
            return False

        velocity_x = sum(
            (time - mean_time) * (point[0] - mean_x)
            for time, point in zip(times, points)
        ) / time_variance
        velocity_y = sum(
            (time - mean_time) * (point[1] - mean_y)
            for time, point in zip(times, points)
        ) / time_variance
        speed = math.hypot(velocity_x, velocity_y)
        if speed < 60 or speed > 1800:
            return False

        direction = (displacement_x / displacement, displacement_y / displacement)
        for index, (start, end) in enumerate(zip(points, points[1:])):
            step_x = end[0] - start[0]
            step_y = end[1] - start[1]
            step_length = math.hypot(step_x, step_y)
            step_elapsed = times[index + 1] - times[index]
            step_speed = step_length / max(step_elapsed, 0.001)
            if step_speed < self.MIN_STEP_SPEED or step_speed > 1800:
                return False
            if step_length >= 2 and (
                step_x * direction[0] + step_y * direction[1]
            ) / step_length < 0.65:
                return False

        squared_error = 0.0
        for time, point in zip(times, points):
            estimate_x = mean_x + velocity_x * (time - mean_time)
            estimate_y = mean_y + velocity_y * (time - mean_time)
            squared_error += (
                (point[0] - estimate_x) ** 2 + (point[1] - estimate_y) ** 2
            )
        if math.sqrt(squared_error / len(points)) > 5:
            return False

        self.velocity = (velocity_x, velocity_y)
        return True
