import math

import cv2


BLUE = (255, 0, 0)
RED = (0, 0, 255)
AMBER = (0, 165, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def draw_bullet_debug_overlay(frame, tracks):
    """Draw confirmed projectile boxes, uncertain candidates, and predictions."""
    frame_height, frame_width = frame.shape[:2]

    for track in tracks:
        if track.confirmed and track.predicted_point is not None:
            center = (round(track.center[0]), round(track.center[1]))
            cv2.line(frame, center, track.predicted_point, RED, 2)
            cv2.circle(frame, track.predicted_point, 4, RED, 2)
            path_label = f"B{track.track_id} path"
            _draw_label(
                frame,
                path_label,
                track.predicted_point,
                WHITE,
                frame_width,
                frame_height,
                font_scale=0.4,
            )

        if track.missed != 0:
            continue

        x, y, width, height = track.roi
        box_color = BLUE if track.confirmed else AMBER
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            box_color,
            3,
        )
        center_x, center_y = round(track.center[0]), round(track.center[1])
        _draw_label(
            frame,
            f"{'B' if track.confirmed else 'C'}{track.track_id} "
            f"({center_x}, {center_y})",
            (x, y - 5),
            box_color,
            frame_width,
            frame_height,
        )


def format_bullet_debug(
    tracks,
    projectile_candidate_count=None,
    motion_candidate_count=None,
):
    """Format detection and active-track details for the UI debug panel."""
    detected_count = sum(
        track.missed == 0 and track.confirmed
        for track in tracks
    )
    candidate_count = (
        sum(track.missed == 0 for track in tracks)
        if projectile_candidate_count is None
        else projectile_candidate_count
    )
    lines = [
        f"Confirmed bullets: {detected_count} | "
        f"Color-motion candidates: {candidate_count} | "
        f"Active tracks: {len(tracks)}"
    ]
    if motion_candidate_count is not None:
        lines.append(f"Raw motion regions: {motion_candidate_count}")

    for track in tracks:
        center_x, center_y = round(track.center[0]), round(track.center[1])
        if track.confirmed and track.predicted_point is not None:
            velocity_x, velocity_y = track.velocity
            speed = math.hypot(velocity_x, velocity_y)
            movement = (
                f"dir=({velocity_x:+.0f}, {velocity_y:+.0f}) px/s "
                f"speed={speed:.0f} px/s; prediction=ready"
            )
        else:
            movement = (
                f"prediction=waiting ({len(track.history)}/"
                f"{track.CONFIRMATION_OBSERVATIONS} observations); "
                "direction/speed unconfirmed"
            )

        state = "confirmed" if track.confirmed else "candidate"
        status = f"missed={track.missed}" if track.missed else "detected"
        lines.append(
            f"{'B' if track.confirmed else 'C'}{track.track_id} "
            f"[{state}]: center=({center_x}, {center_y}); "
            f"{movement}; {status}"
        )

    return "\n".join(lines)


def _draw_label(
    frame,
    text,
    anchor,
    color,
    frame_width,
    frame_height,
    font_scale=0.45,
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )
    x = min(max(0, anchor[0]), max(0, frame_width - text_width))
    y = min(
        max(text_height + baseline, anchor[1]),
        max(text_height + baseline, frame_height - 1),
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        BLACK,
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
