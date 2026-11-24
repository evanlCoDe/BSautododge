import logging

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tracking.bullet_debug_overlay import draw_bullet_debug_overlay
from tracking.player_tracker import PlayerTracker
from tracking.projectile_tracker import ProjectileTrack
from tracking.roi_manager import ROIManager
from tracking.threat_debug_overlay import (
    draw_threat_status_overlay,
    format_threat_debug,
)
from tracking.threat_geometry import assess_threat


THREAT_MARGIN = 10
SOURCE_REGION = (0, 0, 1200, 1600)
OUTPUT_SIZE = (600, 800)
LOGGER = logging.getLogger("threat-replay")


def _process_frame(frame, frame_index, fps, player_tracker, manager, margin):
    timestamp = frame_index / fps
    player_tracker.update(frame)
    manager.update(frame, timestamp=timestamp)

    player_box = player_tracker.last_box
    player_box_source = player_tracker.tracking_source
    bullet_tracks = [
        track
        for track in manager.trackers
        if track.confirmed
        and track.missed == 0
        and track.predicted_point is not None
    ]
    assessments = [
        assess_threat(
            track,
            player_box,
            margin=margin,
            player_box_source=player_box_source,
        )
        for track in bullet_tracks
    ]

    player_tracker.draw(frame)
    draw_bullet_debug_overlay(frame, manager.trackers)
    draw_threat_status_overlay(
        frame,
        player_box,
        player_box_source,
        assessments,
        margin,
    )
    cv2.putText(
        frame,
        f"FRAME {frame_index + 1:06d}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return player_box, player_box_source, bullet_tracks, assessments


def _log_frame(
    frame_index,
    player_box,
    player_box_source,
    bullet_tracks,
    assessments,
    manager,
):
    prefix = f"frame={frame_index + 1:06d}"
    if player_box_source != "detected":
        LOGGER.warning(
            "%s PLAYER_BOX_UNRELIABLE source=%s box=%s",
            prefix,
            player_box_source,
            player_box,
        )
    else:
        LOGGER.info(
            "%s player_box=%s source=detected",
            prefix,
            player_box,
        )

    candidates = [
        track
        for track in manager.trackers
        if not track.confirmed and track.missed == 0
    ]
    if not assessments:
        LOGGER.info(
            "%s NO CONFIRMED BULLETS | color_candidates=%d raw_motion_regions=%d",
            prefix,
            manager.projectile_candidate_count,
            manager.motion_candidate_count,
        )
    else:
        for track, assessment in zip(bullet_tracks, assessments):
            if assessment.is_threat is True:
                decision = "THREAT"
            elif assessment.is_threat is False:
                decision = "NO_THREAT"
            else:
                decision = "UNKNOWN"
            predicted = assessment.predicted_point
            predicted_text = (
                "unavailable"
                if predicted is None
                else f"({predicted[0]},{predicted[1]})"
            )
            current_text = (
                f"({round(track.center[0])},{round(track.center[1])})"
            )
            distance_text = (
                "unavailable"
                if assessment.distance is None
                else f"{assessment.distance:.1f}px"
            )
            LOGGER.info(
                "%s bullet=B%s current=%s predicted=%s distance=%s "
                "decision=%s reason=%s",
                prefix,
                track.track_id,
                current_text,
                predicted_text,
                distance_text,
                decision,
                assessment.reason,
            )

    for candidate in candidates:
        LOGGER.info(
            "%s candidate=C%s center=(%d,%d) decision=NOT_ASSESSED "
            "reason=track has not passed multi-frame projectile confirmation",
            prefix,
            candidate.track_id,
            round(candidate.center[0]),
            round(candidate.center[1]),
        )


def run_headless_replay(
    video_path,
    source_region=SOURCE_REGION,
    output_size=OUTPUT_SIZE,
    margin=THREAT_MARGIN,
):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open gameplay recording: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        capture.release()
        raise ValueError(f"Recording has invalid frame rate: {video_path}")

    player_tracker = PlayerTracker()
    manager = ROIManager()
    source_x, source_y, source_width, source_height = source_region
    output_width, output_height = output_size
    frame_index = 0
    summary = {
        "frames": 0,
        "player_detected": 0,
        "player_estimated_or_stale": 0,
        "player_missing": 0,
        "bullet_assessments": 0,
        "threats": 0,
        "no_threats": 0,
        "unknown": 0,
        "first_trigger_frame": None,
    }

    try:
        while True:
            success, source_frame = capture.read()
            if not success:
                break
            frame_height, frame_width = source_frame.shape[:2]
            if (
                source_x + source_width > frame_width
                or source_y + source_height > frame_height
            ):
                raise ValueError(
                    f"Replay crop {source_region} exceeds video frame "
                    f"{frame_width}x{frame_height}"
                )

            frame = source_frame[
                source_y:source_y + source_height,
                source_x:source_x + source_width,
            ]
            frame = cv2.resize(
                frame,
                (output_width, output_height),
                interpolation=cv2.INTER_AREA,
            )
            player_box, player_source, bullet_tracks, assessments = _process_frame(
                frame,
                frame_index,
                fps,
                player_tracker,
                manager,
                margin,
            )
            _log_frame(
                frame_index,
                player_box,
                player_source,
                bullet_tracks,
                assessments,
                manager,
            )

            summary["frames"] += 1
            if player_source == "detected":
                summary["player_detected"] += 1
            elif player_source in ("template", "stale"):
                summary["player_estimated_or_stale"] += 1
            else:
                summary["player_missing"] += 1
            summary["bullet_assessments"] += len(assessments)
            for assessment in assessments:
                if assessment.is_threat is True:
                    summary["threats"] += 1
                    if summary["first_trigger_frame"] is None:
                        summary["first_trigger_frame"] = frame_index + 1
                elif assessment.is_threat is False:
                    summary["no_threats"] += 1
                else:
                    summary["unknown"] += 1
            frame_index += 1
    finally:
        capture.release()

    LOGGER.info(
        "REPLAY SUMMARY frames=%d player_detected=%d "
        "player_estimated_or_stale=%d player_missing=%d "
        "bullet_assessments=%d threats=%d no_threats=%d unknown=%d "
        "first_trigger_frame=%s",
        summary["frames"],
        summary["player_detected"],
        summary["player_estimated_or_stale"],
        summary["player_missing"],
        summary["bullet_assessments"],
        summary["threats"],
        summary["no_threats"],
        summary["unknown"],
        summary["first_trigger_frame"],
    )
    return summary


class ThreatReplayWindow(QMainWindow):
    """Paused, frame-steppable threat inspection with no game input controls."""

    def __init__(
        self,
        video_path,
        source_region=SOURCE_REGION,
        output_size=OUTPUT_SIZE,
        margin=THREAT_MARGIN,
    ):
        super().__init__()
        self.video_path = str(video_path)
        self.source_region = source_region
        self.output_size = output_size
        self.margin = margin
        self.capture = cv2.VideoCapture(self.video_path)
        if not self.capture.isOpened():
            raise OSError(f"Could not open gameplay recording: {self.video_path}")

        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.fps or self.fps <= 0 or self.total_frames <= 0:
            self.capture.release()
            raise ValueError(f"Recording has invalid timing information: {self.video_path}")

        self.frame_index = -1
        self.player_tracker = PlayerTracker()
        self.manager = ROIManager()
        self.setWindowTitle("Milestone 4 - Threat Detection Replay (No Game Input)")

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(*output_size)
        self.image_label.setScaledContents(True)

        self.debug_panel = QPlainTextEdit()
        self.debug_panel.setReadOnly(True)
        self.debug_panel.setMinimumWidth(390)

        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_playback)
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.step_frame(-1))
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(lambda: self.step_frame(1))

        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(1, self.total_frames)
        self.frame_spin.setValue(1)
        self.frame_spin.valueChanged.connect(self._frame_selected)
        self.frame_total = QLabel(f"/ {self.total_frames}")

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.previous_button)
        controls.addWidget(self.next_button)
        controls.addWidget(QLabel("Frame:"))
        controls.addWidget(self.frame_spin)
        controls.addWidget(self.frame_total)
        controls.addStretch(1)

        display = QHBoxLayout()
        display.addWidget(self.image_label, 3)
        display.addWidget(self.debug_panel, 2)

        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addLayout(display)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance_frame)
        self._load_frame(0, log=True)

    def toggle_playback(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Play")
        else:
            self.timer.start(max(1, round(1000 / self.fps)))
            self.play_button.setText("Pause")

    def step_frame(self, amount):
        self.timer.stop()
        self.play_button.setText("Play")
        target = min(
            self.total_frames - 1,
            max(0, self.frame_index + amount),
        )
        self._load_frame(target, log=True)

    def _frame_selected(self, frame_number):
        target = frame_number - 1
        if target != self.frame_index:
            self.timer.stop()
            self.play_button.setText("Play")
            self._load_frame(target, log=True)

    def _advance_frame(self):
        target = self.frame_index + 1
        if target >= self.total_frames:
            self.timer.stop()
            self.play_button.setText("Play")
            return
        if not self._load_frame(target, log=True, reset_pipeline=False):
            self.timer.stop()
            self.play_button.setText("Play")

    def _load_frame(self, target, log, reset_pipeline=True):
        if reset_pipeline:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.player_tracker = PlayerTracker()
            self.manager = ROIManager()
            current_source_frame = None
            for frame_index in range(target + 1):
                success, current_source_frame = self.capture.read()
                if not success:
                    return False
                frame = self._normalize_frame(current_source_frame)
                result = _process_frame(
                    frame,
                    frame_index,
                    self.fps,
                    self.player_tracker,
                    self.manager,
                    self.margin,
                )
            frame_index = target
        else:
            success, current_source_frame = self.capture.read()
            if not success:
                return False
            frame_index = target
            frame = self._normalize_frame(current_source_frame)
            result = _process_frame(
                frame,
                frame_index,
                self.fps,
                self.player_tracker,
                self.manager,
                self.margin,
            )

        player_box, player_source, bullet_tracks, assessments = result
        if log:
            _log_frame(
                frame_index,
                player_box,
                player_source,
                bullet_tracks,
                assessments,
                self.manager,
            )
        self._display_frame(frame, frame_index)
        self.debug_panel.setPlainText(
            format_threat_debug(
                frame_index + 1,
                player_box,
                player_source,
                assessments,
                self.manager.trackers,
                self.margin,
            )
        )
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(frame_index + 1)
        self.frame_spin.blockSignals(False)
        self.frame_index = frame_index
        return True

    def _normalize_frame(self, source_frame):
        source_x, source_y, source_width, source_height = self.source_region
        frame_height, frame_width = source_frame.shape[:2]
        if (
            source_x + source_width > frame_width
            or source_y + source_height > frame_height
        ):
            raise ValueError(
                f"Replay crop {self.source_region} exceeds video frame "
                f"{frame_width}x{frame_height}"
            )
        frame = source_frame[
            source_y:source_y + source_height,
            source_x:source_x + source_width,
        ]
        return cv2.resize(
            frame,
            self.output_size,
            interpolation=cv2.INTER_AREA,
        )

    def _display_frame(self, frame, frame_index):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format_RGB888,
        ).copy()
        self.image_label.setPixmap(QPixmap.fromImage(image))
        self.setWindowTitle(
            f"Milestone 4 - Threat Detection Replay "
            f"({frame_index + 1}/{self.total_frames}; no game input)"
        )

    def closeEvent(self, event):
        self.timer.stop()
        self.capture.release()
        super().closeEvent(event)
