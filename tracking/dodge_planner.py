import math

from tracking.threat_geometry import segment_intersects_box


class DodgePlanner:
    """Choose the movement with the most predicted clearance from threats."""

    DIRECTIONS = {
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
        "forward": (0.0, -1.0),
        "backward": (0.0, 1.0),
    }

    def __init__(
        self,
        dodge_distance=195.0,
        dodge_speed=130.0,
        horizon=0.75,
        boundary_margin=35.0,
    ):
        self.dodge_distance = dodge_distance
        self.dodge_speed = dodge_speed
        self.horizon = horizon
        self.boundary_margin = boundary_margin

    def choose_direction(
        self,
        player_position,
        threats,
        frame_shape,
        player_box=None,
    ):
        frame_height, frame_width = frame_shape[:2]
        px, py = player_position
        available = {
            "left": px - self.boundary_margin,
            "right": frame_width - self.boundary_margin - px,
            "forward": py - self.boundary_margin,
            "backward": frame_height - self.boundary_margin - py,
        }

        candidates = []
        for direction, (unit_x, unit_y) in self.DIRECTIONS.items():
            space = max(0.0, available[direction])
            if space < 1:
                continue
            movement = min(self.dodge_distance, space)
            clearance = self._minimum_clearance(
                player_position,
                (unit_x, unit_y),
                movement,
                threats,
            )
            # Prefer more room when two directions provide similar clearance.
            score = clearance + min(movement, self.dodge_distance) * 0.05
            line_conflicts = 0
            if player_box is not None:
                moved_box = (
                    player_box[0] + unit_x * movement,
                    player_box[1] + unit_y * movement,
                    player_box[2],
                    player_box[3],
                )
                line_conflicts = sum(
                    segment_intersects_box(
                        threat.center,
                        threat.predicted_point
                        or (
                            int(threat.center[0] + threat.velocity[0] * 0.25),
                            int(threat.center[1] + threat.velocity[1] * 0.25),
                        ),
                        moved_box,
                        margin=8,
                    )
                    for threat in threats
                )
            candidates.append((-line_conflicts, score, space, direction))

        if not candidates:
            return max(available, key=available.get)
        safe_candidates = [candidate for candidate in candidates if candidate[0] == 0]
        return max(safe_candidates or candidates)[3]

    def plan_dodge(self, player_position, threats, frame_shape, player_box=None):
        direction = self.choose_direction(
            player_position,
            threats,
            frame_shape,
            player_box,
        )
        frame_height, frame_width = frame_shape[:2]
        px, py = player_position
        available = {
            "left": px - self.boundary_margin,
            "right": frame_width - self.boundary_margin - px,
            "forward": py - self.boundary_margin,
            "backward": frame_height - self.boundary_margin - py,
        }
        unit = self.DIRECTIONS[direction]
        maximum_movement = min(
            self.dodge_distance,
            max(0.0, available[direction]),
        )
        fastest_threat = max(
            math.hypot(*threat.velocity) for threat in threats
        )
        target_clearance = 52.0 + min(24.0, fastest_threat * 0.025)
        if self._minimum_clearance(
            player_position,
            unit,
            maximum_movement,
            threats,
        ) < target_clearance:
            required_movement = maximum_movement
        else:
            low, high = 0.0, maximum_movement
            for _ in range(12):
                middle = (low + high) / 2
                if self._minimum_clearance(
                    player_position,
                    unit,
                    middle,
                    threats,
                ) >= target_clearance:
                    high = middle
                else:
                    low = middle
            required_movement = high

        duration = required_movement / self.dodge_speed
        duration = max(0.2, min(1.5, duration))
        return direction, duration

    def _minimum_clearance(self, player_position, direction, movement, threats):
        minimum = float("inf")
        samples = 16
        for threat in threats:
            for index in range(samples + 1):
                elapsed = self.horizon * index / samples
                if elapsed == 0:
                    continue
                traveled = min(movement, self.dodge_speed * elapsed)
                player_x = player_position[0] + direction[0] * traveled
                player_y = player_position[1] + direction[1] * traveled
                bullet_x = threat.center[0] + threat.velocity[0] * elapsed
                bullet_y = threat.center[1] + threat.velocity[1] * elapsed
                minimum = min(
                    minimum,
                    math.hypot(bullet_x - player_x, bullet_y - player_y),
                )
        return minimum
