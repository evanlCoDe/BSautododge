
from PySide6.QtWidgets import (
    QMainWindow,
    QLabel,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QSpinBox,
    QPlainTextEdit,
)
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
import time
import cv2

from capture.screen_capture import ScreenCapture
from control.dodge_executor import DodgeExecutor
from control.keyboard_events import KeyboardEvents
from tracking.dodge_planner import DodgePlanner
from tracking.bullet_debug_overlay import (
    draw_bullet_debug_overlay,
    format_bullet_debug,
)
from tracking.player_tracker import PlayerTracker
from tracking.roi_manager import ROIManager
from tracking.threat_geometry import intersecting_threats


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Screen Tracker V2")

        self.cap = ScreenCapture()
        self.manager = ROIManager()
        self.player_tracker = PlayerTracker()
        self.keyboard = KeyboardEvents()
        self.dodge_planner = DodgePlanner()
        self.dodge_executor = DodgeExecutor(self.keyboard, self.dodge_planner)

        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setScaledContents(True)

        self.bullet_debug = QPlainTextEdit()
        self.bullet_debug.setReadOnly(True)
        self.bullet_debug.setMaximumHeight(110)
        self.bullet_debug.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
        )

        self.width_spin = QSpinBox()
        self.width_spin.setRange(100, self.cap.max_width)
        self.width_spin.setValue(self.cap.width)
        self.width_spin.setSuffix(" px")
        self.width_spin.valueChanged.connect(self.update_region)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(100, self.cap.max_height)
        self.height_spin.setValue(self.cap.height)
        self.height_spin.setSuffix(" px")
        self.height_spin.valueChanged.connect(self.update_region)

        self.left_spin = QSpinBox()
        self.left_spin.setRange(
            self.cap.monitor_left,
            self.cap.monitor_left + self.cap.max_width - self.cap.width,
        )
        self.left_spin.setValue(self.cap.left)
        self.left_spin.setSuffix(" px")
        self.left_spin.valueChanged.connect(self.update_region)

        self.top_spin = QSpinBox()
        self.top_spin.setRange(
            self.cap.monitor_top,
            self.cap.monitor_top + self.cap.max_height - self.cap.height,
        )
        self.top_spin.setValue(self.cap.top)
        self.top_spin.setSuffix(" px")
        self.top_spin.valueChanged.connect(self.update_region)

        controls = QWidget()
        controls_layout = QHBoxLayout()
        controls_layout.addWidget(QLabel("Left:"))
        controls_layout.addWidget(self.left_spin)
        controls_layout.addWidget(QLabel("Top:"))
        controls_layout.addWidget(self.top_spin)
        controls_layout.addWidget(QLabel("Width:"))
        controls_layout.addWidget(self.width_spin)
        controls_layout.addWidget(QLabel("Height:"))
        controls_layout.addWidget(self.height_spin)
        controls_layout.addStretch(1)
        controls.setLayout(controls_layout)

        central = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(controls)
        layout.addWidget(self.label)
        layout.addWidget(self.bullet_debug)
        central.setLayout(layout)
        self.setCentralWidget(central)

        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

        self.update_region()

    def update_region(self):
        width = self.width_spin.value()
        height = self.height_spin.value()
        self.left_spin.setRange(
            self.cap.monitor_left,
            self.cap.monitor_left + self.cap.max_width - width,
        )
        self.top_spin.setRange(
            self.cap.monitor_top,
            self.cap.monitor_top + self.cap.max_height - height,
        )
        self.cap.set_region(
            width,
            height,
            self.left_spin.value(),
            self.top_spin.value(),
        )
        self.statusBar().showMessage(f"Capture region: {width}x{height}")

    def tick(self):
        frame = self.cap.grab()
        now = time.monotonic()
        player_position = self.player_tracker.update(frame)
        self.player_tracker.draw(frame)
        self.manager.update(frame)
        player_box = self.player_tracker.last_box
        prediction_tracks = [
            track
            for track in self.manager.trackers
            if track.confirmed
            and track.missed <= 3
            and track.predicted_point is not None
        ]
        threats = intersecting_threats(player_box, prediction_tracks, margin=10)

        movement = self.dodge_executor.update(
            now,
            player_position,
            threats,
            frame.shape,
            player_box,
            prediction_tracks,
            active_track_ids=[
                track.track_id
                for track in self.manager.trackers
            ],
        )

        draw_bullet_debug_overlay(frame, self.manager.trackers)

        if threats and player_box is not None:
            x, y, width, height = player_box
            cv2.rectangle(
                frame,
                (x - 3, y - 3),
                (x + width + 3, y + height + 3),
                (0, 0, 255),
                3,
            )
            cv2.putText(
                frame,
                "THREAT LINE INTERSECTS PLAYER",
                (max(0, x), max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        active = self.dodge_executor.active_dodge
        executor_status = "EXECUTOR: ACTIVE" if active is not None else "EXECUTOR: IDLE"
        if active is not None:
            remaining = max(0.0, active["until"] - now)
            executor_status += (
                f" {active['direction'].upper()} {remaining:.1f}s"
            )
        cv2.putText(
            frame,
            executor_status,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255) if active is not None else (0, 255, 255),
            2,
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(qimg))
        bullet_debug_text = format_bullet_debug(
            self.manager.trackers,
            self.manager.projectile_candidate_count,
            self.manager.motion_candidate_count,
        )
        if self.bullet_debug.toPlainText() != bullet_debug_text:
            self.bullet_debug.setPlainText(bullet_debug_text)

        # show another window with the diff image from RoiDetector
        # if self.manager.detector.diff_img is not None:
        #     diff_rgb = cv2.cvtColor(self.manager.detector.diff_img, cv2.COLOR_GRAY2RGB)
        #     h, w, ch = diff_rgb.shape
        #     bytes_per_line = ch * w
        #     qimg_diff = QImage(diff_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        #     if not hasattr(self, 'diff_window'):
        #         self.diff_window = QLabel()
        #         self.diff_window.setWindowTitle("Difference Image")
        #         self.diff_window.setAlignment(Qt.AlignCenter)
        #         self.diff_window.setScaledContents(True)
        #         self.diff_window.resize(w, h)
        #         self.diff_window.show()
        #     self.diff_window.setPixmap(QPixmap.fromImage(qimg_diff))

        # show another window with the binary image from RoiDetector
        if self.manager.detector.binary_img is not None:
            binary_rgb = cv2.cvtColor(
                self.manager.detector.binary_img,
                cv2.COLOR_GRAY2RGB,
            )
            binary_h, binary_w, binary_ch = binary_rgb.shape
            binary_bytes_per_line = binary_ch * binary_w
            binary_qimg = QImage(
                binary_rgb.data,
                binary_w,
                binary_h,
                binary_bytes_per_line,
                QImage.Format_RGB888,
            )
           
            if not hasattr(self, "binary_window"):
                self.binary_window = QLabel()
                self.binary_window.setWindowTitle("Binary Image")
                self.binary_window.setAlignment(Qt.AlignCenter)
                self.binary_window.setScaledContents(True)
                self.binary_window.resize(binary_w, binary_h)
                self.binary_window.show()


            self.binary_window.setPixmap(QPixmap.fromImage(binary_qimg.copy()))

        self.statusBar().showMessage(
            f"Capture region: {self.cap.width}x{self.cap.height}  "
            f"Player={self.player_tracker.tracking_source}  "
            f"confirmed bullets={sum(track.missed == 0 and track.confirmed for track in self.manager.trackers)}  "
            f"active tracks={len(self.manager.trackers)}  "
            f"line threats={len(threats)}  "
            f"{movement}  {executor_status}"
        )

    def closeEvent(self, event):
        self.keyboard.release_all()
        super().closeEvent(event)
       
