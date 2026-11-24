import cv2

from tracking.projectile_tracker import ProjectileTrack


THREAT_RED = (0, 0, 255)
NO_THREAT_GREEN = (0, 200, 0)
UNKNOWN_AMBER = (0, 165, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def draw_threat_status_overlay(
    frame,
    player_box,
    player_box_source,
    assessments,
    margin=10,
):
    frame_height, frame_width = frame.shape[:2]
    threat_count = sum(assessment.is_threat is True for assessment in assessments)
    if player_box is not None:
        if threat_count:
            margin_color = THREAT_RED
        elif assessments and all(
            assessment.is_threat is False
            for assessment in assessments
        ):
            margin_color = NO_THREAT_GREEN
        else:
            margin_color = UNKNOWN_AMBER
        x, y, width, height = player_box
        cv2.rectangle(
            frame,
            (x - margin, y - margin),
            (x + width + margin, y + height + margin),
            margin_color,
            1,
        )

    source_label = {
        "detected": "PLAYER BOX: DETECTED",
        "template": "PLAYER BOX: TEMPLATE-TRACKED",
        "stale": "PLAYER BOX: STALE - UNCERTAIN",
        "missing": "PLAYER BOX: MISSING",
    }.get(player_box_source, f"PLAYER BOX: {player_box_source.upper()}")
    source_color = (
        NO_THREAT_GREEN if player_box_source == "detected" else UNKNOWN_AMBER
    )
    _draw_text(
        frame,
        source_label,
        (10, 52),
        source_color,
        frame_width,
        frame_height,
    )

    for assessment in assessments:
        if assessment.predicted_point is None:
            continue
        if assessment.is_threat is True:
            status = "THREAT"
            color = THREAT_RED
        elif assessment.is_threat is False:
            status = "NO THREAT"
            color = NO_THREAT_GREEN
        else:
            status = "UNKNOWN"
            color = UNKNOWN_AMBER
        if player_box_source not in ("detected", "missing"):
            status += " (BOX UNCERTAIN)"

        distance = (
            "n/a"
            if assessment.distance is None
            else f"{assessment.distance:.1f}px"
        )
        predicted_x, predicted_y = assessment.predicted_point
        _draw_text(
            frame,
            f"B{assessment.track_id} {status} d={distance}",
            (predicted_x + 6, predicted_y - 8),
            color,
            frame_width,
            frame_height,
            font_scale=0.42,
        )


def format_threat_debug(
    frame_number,
    player_box,
    player_box_source,
    assessments,
    tracks,
    margin=10,
):
    reliability = {
        "detected": "reliable direct detection",
        "template": "estimated by template tracking",
        "stale": "UNRELIABLE stale box",
        "missing": "UNAVAILABLE",
    }.get(player_box_source, f"unknown source: {player_box_source}")
    box_text = "unavailable" if player_box is None else str(player_box)
    confirmed_count = sum(
        track.confirmed and track.missed == 0
        for track in tracks
    )
    candidates = [
        track
        for track in tracks
        if not track.confirmed and track.missed == 0
    ]
    lines = [
        f"Frame {frame_number:06d} | threat margin={margin}px | "
        f"prediction horizon={ProjectileTrack.PREDICTION_HORIZON_SECONDS:.2f}s "
        f"({ProjectileTrack.PREDICTION_EXTENSION_FACTOR}x)",
        f"Player box: {box_text} | source={player_box_source} | {reliability}",
        (
            f"Confirmed bullets={confirmed_count} | "
            f"unconfirmed candidates={len(candidates)}"
        ),
    ]

    if not assessments:
        lines.append("Threat status: NO CONFIRMED BULLETS TO ASSESS")

    for assessment in assessments:
        if assessment.is_threat is True:
            status = "THREAT"
        elif assessment.is_threat is False:
            status = "NO THREAT"
        else:
            status = "UNKNOWN"
        if assessment.predicted_point is None:
            predicted_text = "unavailable"
        else:
            predicted_text = (
                f"({assessment.predicted_point[0]}, "
                f"{assessment.predicted_point[1]})"
            )
        if assessment.current_point is None:
            current_text = "unavailable"
        else:
            current_text = (
                f"({round(assessment.current_point[0])}, "
                f"{round(assessment.current_point[1])})"
            )
        distance_text = (
            "unavailable"
            if assessment.distance is None
            else f"{assessment.distance:.1f}px"
        )
        lines.extend(
            (
                f"B{assessment.track_id}: {status} | current={current_text} "
                f"| predicted={predicted_text} | distance={distance_text}",
                f"  reason: {assessment.reason}",
            )
        )

    for candidate in candidates:
        center = tuple(round(value) for value in candidate.center)
        lines.append(
            f"C{candidate.track_id} at {center}: NOT ASSESSED "
            "(unconfirmed candidate; no reliable path)"
        )
    return "\n".join(lines)


def _draw_text(
    frame,
    text,
    anchor,
    color,
    frame_width,
    frame_height,
    font_scale=0.48,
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
