import cv2
import numpy as np


class PlayerTracker:
    """Track the green player marker and its nearby health bar."""

    def __init__(
        self,
        template_match_threshold=0.55,
        template_search_padding=120,
        max_lost_frames=30,
    ):
        self.last_position = None
        self.last_box = None
        self.lost_frames = 0
        self.green_template = None
        self.template_match_threshold = template_match_threshold
        self.template_search_padding = template_search_padding
        self.max_lost_frames = max_lost_frames
        self.tracking_source = "missing"

    @staticmethod
    def _green_mask(frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([35, 80, 50]),
            np.array([90, 255, 255]),
        )
        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )

    def _find_player_circle(self, frame):
        mask = self._green_mask(frame)
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 50:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            ratio = width / max(height, 1)
            fill = cv2.countNonZero(mask[y:y + height, x:x + width]) / (width * height)
            if (
                0.4 < ratio < 2.5
                and width > 10
                and height > 10
                and fill < 0.5
            ):
                candidates.append((area, (x, y, width, height)))
        return max(candidates, default=(0, None), key=lambda candidate: candidate[0])[1]

    @staticmethod
    def _find_health_bar(frame, circle):
        if circle is None:
            return None

        cx, cy, cw, ch = circle
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array([35, 80, 80]), np.array([90, 255, 255]))
        yellow = cv2.inRange(hsv, np.array([15, 80, 80]), np.array([35, 255, 255]))
        red_low = cv2.inRange(hsv, np.array([0, 80, 80]), np.array([10, 255, 255]))
        red_high = cv2.inRange(hsv, np.array([170, 80, 80]), np.array([180, 255, 255]))
        mask = green | yellow | red_low | red_high
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []
        circle_center_x = cx + cw / 2
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            ratio = width / max(height, 1)
            if (
                y < cy
                and abs(x + width / 2 - circle_center_x) < 40
                and width > 15
                and height < 15
                and ratio > 2
            ):
                distance = abs(circle_center_x - (x + width / 2)) + cy - y
                candidates.append((distance, (x, y, width, height)))
        return min(candidates, default=(0, None), key=lambda item: item[0])[1]

    def _track_template(self, frame):
        if self.green_template is None or self.last_box is None:
            return False

        x, y, width, height = self.last_box
        frame_height, frame_width = frame.shape[:2]
        padding = self.template_search_padding
        left = max(0, x - padding)
        top = max(0, y - padding)
        right = min(frame_width, x + width + padding)
        bottom = min(frame_height, y + height + padding)
        search = self._green_mask(frame)[top:bottom, left:right]
        template_height, template_width = self.green_template.shape
        if (
            search.shape[0] < template_height
            or search.shape[1] < template_width
        ):
            return False

        result = cv2.matchTemplate(
            search,
            self.green_template,
            cv2.TM_CCOEFF_NORMED,
        )
        _, score, _, location = cv2.minMaxLoc(result)
        if score < self.template_match_threshold:
            return False

        new_x = left + location[0]
        new_y = top + location[1]
        matched = search[
            location[1]:location[1] + template_height,
            location[0]:location[0] + template_width,
        ]
        if cv2.countNonZero(matched) < cv2.countNonZero(self.green_template) * 0.3:
            return False

        self.last_box = (new_x, new_y, template_width, template_height)
        self.last_position = (
            new_x + template_width // 2,
            new_y + template_height // 2,
        )
        self.tracking_source = "template"
        self.lost_frames = 0
        return True

    def _remember_player(self, frame, circle):
        x, y, width, height = circle
        player_x = x + width // 2
        player_y = y + height // 2
        box = (player_x - 30, player_y - 30, 60, 60)
        frame_height, frame_width = frame.shape[:2]
        left = max(0, box[0])
        top = max(0, box[1])
        right = min(frame_width, box[0] + box[2])
        bottom = min(frame_height, box[1] + box[3])
        template = self._green_mask(frame)[top:bottom, left:right]
        green_pixels = cv2.countNonZero(template)

        self.last_position = (player_x, player_y)
        self.last_box = box
        self.lost_frames = 0
        self.tracking_source = "detected"
        if green_pixels >= 20 and green_pixels < template.size * 0.9:
            self.green_template = template

    def update(self, frame):
        circle = self._find_player_circle(frame)
        if circle is not None and self._find_health_bar(frame, circle) is not None:
            self._remember_player(frame, circle)
            return self.last_position

        self.lost_frames += 1
        if self.last_position is not None and self.lost_frames <= self.max_lost_frames:
            if self._track_template(frame):
                return self.last_position
            self.tracking_source = "stale"
            return self.last_position

        self.last_position = None
        self.last_box = None
        self.green_template = None
        self.tracking_source = "missing"
        return None

    def draw(self, frame):
        if self.last_box is None:
            return
        x, y, width, height = self.last_box
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (0, 255, 255),
            2,
        )
        if self.last_position is not None:
            cv2.circle(frame, self.last_position, 5, (0, 255, 255), -1)
