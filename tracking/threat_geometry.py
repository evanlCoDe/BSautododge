from dataclasses import dataclass
import math
from typing import Optional, Tuple


Point = Tuple[float, float]


@dataclass(frozen=True)
class ThreatAssessment:
    track_id: Optional[int]
    current_point: Optional[Point]
    predicted_point: Optional[Point]
    is_threat: Optional[bool]
    distance: Optional[float]
    reason: str
    player_box_source: str


def intersecting_threats(player_box, tracks, margin=10):
    if player_box is None:
        return []
    return [
        track
        for track in tracks
        if track.predicted_point is not None
        and assess_threat(track, player_box, margin).is_threat
    ]


def assess_threat(
    track,
    player_box,
    margin=10,
    player_box_source="detected",
):
    predicted_point = track.predicted_point
    track_id = getattr(track, "track_id", None)
    if predicted_point is None:
        return ThreatAssessment(
            track_id,
            getattr(track, "center", None),
            None,
            None,
            None,
            "no predicted path is available",
            player_box_source,
        )
    if player_box is None:
        return ThreatAssessment(
            track_id,
            getattr(track, "center", None),
            predicted_point,
            None,
            None,
            f"player box unavailable (tracking source: {player_box_source})",
            player_box_source,
        )

    distance = segment_distance_to_box(
        track.center,
        predicted_point,
        player_box,
    )
    intersects_player = segment_intersects_box(
        track.center,
        predicted_point,
        player_box,
        margin=0,
    )
    inside_margin = segment_intersects_box(
        track.center,
        predicted_point,
        player_box,
        margin,
    )

    if intersects_player:
        is_threat = True
        reason = "predicted path intersects player box"
    elif inside_margin:
        is_threat = True
        reason = (
            f"within {margin}px axis-aligned safety margin "
            f"(nearest distance {distance:.1f}px)"
        )
    else:
        is_threat = False
        reason = (
            f"outside {margin}px axis-aligned safety margin "
            f"(nearest distance {distance:.1f}px)"
        )

    if player_box_source != "detected":
        source_description = {
            "template": "template-tracked",
            "stale": "stale",
        }.get(player_box_source, player_box_source)
        reason += f"; player box {source_description} (assessment uncertain)"

    return ThreatAssessment(
        track_id,
        track.center,
        predicted_point,
        is_threat,
        distance,
        reason,
        player_box_source,
    )


def segment_distance_to_box(start, end, box):
    """Return Euclidean distance from a finite segment to an axis-aligned box."""
    if segment_intersects_box(start, end, box, margin=0):
        return 0.0

    x, y, width, height = box
    left, right = x, x + width
    top, bottom = y, y + height
    corners = (
        (left, top),
        (right, top),
        (right, bottom),
        (left, bottom),
    )
    distances = [
        _point_to_box_distance(start, box),
        _point_to_box_distance(end, box),
    ]
    distances.extend(
        _point_to_segment_distance(corner, start, end)
        for corner in corners
    )
    return min(distances)


def _point_to_box_distance(point, box):
    x, y, width, height = box
    horizontal = max(x - point[0], 0.0, point[0] - (x + width))
    vertical = max(y - point[1], 0.0, point[1] - (y + height))
    return math.hypot(horizontal, vertical)


def _point_to_segment_distance(point, start, end):
    delta_x = end[0] - start[0]
    delta_y = end[1] - start[1]
    length_squared = delta_x * delta_x + delta_y * delta_y
    if length_squared == 0:
        return math.hypot(point[0] - start[0], point[1] - start[1])

    projection = (
        (point[0] - start[0]) * delta_x
        + (point[1] - start[1]) * delta_y
    ) / length_squared
    projection = min(1.0, max(0.0, projection))
    nearest_x = start[0] + projection * delta_x
    nearest_y = start[1] + projection * delta_y
    return math.hypot(point[0] - nearest_x, point[1] - nearest_y)


def segment_intersects_box(start, end, box, margin=10):
    """Return whether a finite prediction segment crosses an expanded box."""
    x, y, width, height = box
    left = x - margin
    right = x + width + margin
    top = y - margin
    bottom = y + height + margin

    start_x, start_y = start
    end_x, end_y = end
    delta_x = end_x - start_x
    delta_y = end_y - start_y
    lower = 0.0
    upper = 1.0

    for p, q in (
        (-delta_x, start_x - left),
        (delta_x, right - start_x),
        (-delta_y, start_y - top),
        (delta_y, bottom - start_y),
    ):
        if p == 0:
            if q < 0:
                return False
            continue

        ratio = q / p
        if p < 0:
            lower = max(lower, ratio)
        else:
            upper = min(upper, ratio)
        if lower > upper:
            return False

    return True
