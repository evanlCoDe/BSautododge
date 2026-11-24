import cv2
import numpy as np


class RoiDetector:
    """Find projectile-colored moving regions after compensating for camera translation."""

    def __init__(
        self,
        motion_threshold=30,
        minimum_area=8,
        maximum_area=600,
        maximum_dimension=40,
    ):
        self.prev_frame = None
        self.prev_gray = None
        self.motion_threshold = motion_threshold
        self.minimum_area = minimum_area
        self.maximum_area = maximum_area
        self.maximum_dimension = maximum_dimension
        self.binary_img = None
        self.motion_img = None
        self.diff_img = None

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        if self.prev_gray is None:
            self.prev_frame = frame.copy()
            self.prev_gray = gray
            self.motion_img = np.zeros_like(gray)
            self.binary_img = self.motion_img.copy()
            return []

        height, width = gray.shape
        shift = self._estimate_camera_shift(gray)

        # A large camera jump cannot be reliably separated from object motion.
        # Skip that frame rather than creating a screen full of false objects.
        if abs(shift[0]) > width * 0.08 or abs(shift[1]) > height * 0.08:
            self.prev_frame = frame.copy()
            self.prev_gray = gray
            self.motion_img = np.zeros_like(gray)
            self.binary_img = self.motion_img.copy()
            self.diff_img = self.motion_img.copy()
            return []

        dx, dy = shift
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned_previous = cv2.warpAffine(
            self.prev_frame,
            transform,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        aligned_previous = cv2.GaussianBlur(aligned_previous, (3, 3), 0)
        valid = cv2.warpAffine(
            np.full_like(gray, 255),
            transform,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )

        smoothed_current = cv2.GaussianBlur(frame, (3, 3), 0)
        color_diff = cv2.absdiff(smoothed_current, aligned_previous)
        blue, green, red = cv2.split(color_diff)
        color_diff = cv2.max(cv2.max(blue, green), red)
        previous_saturation = cv2.cvtColor(
            aligned_previous,
            cv2.COLOR_BGR2HSV,
        )[:, :, 1]
        current_saturation = cv2.cvtColor(
            smoothed_current,
            cv2.COLOR_BGR2HSV,
        )[:, :, 1]
        saturation_diff = cv2.absdiff(
            current_saturation,
            previous_saturation,
        )
        diff = cv2.max(color_diff, saturation_diff)
        _, motion = cv2.threshold(
            diff,
            self.motion_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        motion = cv2.bitwise_and(motion, valid)
        motion = cv2.morphologyEx(
            motion,
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8),
        )
        self.diff_img = diff

        # Join the old and new silhouettes of a fast, compact object into one
        # candidate while retaining the unexpanded motion mask for area checks.
        grouped = cv2.dilate(
            motion,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            grouped,
            connectivity=8,
        )

        detections = []
        for label in range(1, count):
            x, y, box_width, box_height, _ = stats[label]
            if (
                box_width < 3
                or box_height < 3
                or box_width > self.maximum_dimension
                or box_height > self.maximum_dimension
            ):
                continue

            changed_pixels = cv2.countNonZero(
                motion[y:y + box_height, x:x + box_width]
            )
            aspect_ratio = max(box_width / box_height, box_height / box_width)
            fill_ratio = changed_pixels / max(1, box_width * box_height)
            if (
                self.minimum_area <= changed_pixels <= self.maximum_area
                and aspect_ratio <= 4.0
                and fill_ratio >= 0.08
            ):
                detections.append((int(x), int(y), int(box_width), int(box_height)))

        self.motion_img = motion
        self.binary_img = motion.copy()
        self.prev_frame = frame.copy()
        self.prev_gray = gray
        return detections

    def detect_projectile_candidates(self, frame):
        """Return moving red/magenta components with compact projectile-like shapes."""
        if self.motion_img is None:
            self.binary_img = np.zeros(frame.shape[:2], dtype=np.uint8)
            return []

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        magenta_mask = cv2.inRange(
            hsv,
            np.array((135, 100, 80), dtype=np.uint8),
            np.array((179, 255, 255), dtype=np.uint8),
        )
        moving_color = cv2.bitwise_and(magenta_mask, self.motion_img)
        self.binary_img = moving_color

        contours, _ = cv2.findContours(
            magenta_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, width, height = cv2.boundingRect(contour)
            longest_side = max(width, height)
            shortest_side = min(width, height)
            aspect_ratio = longest_side / max(shortest_side, 1)
            if (
                area < 30
                or area > 800
                or longest_side < 14
                or shortest_side < 3
                or longest_side > 65
                or aspect_ratio < 1.2
                or aspect_ratio > 6.0
            ):
                continue

            moving_pixels = cv2.countNonZero(
                moving_color[y:y + height, x:x + width]
            )
            if moving_pixels < max(4, int(area * 0.015)):
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            center = (
                moments["m10"] / moments["m00"],
                moments["m01"] / moments["m00"],
            )
            roi = (int(x), int(y), int(width), int(height))
            candidates.append((roi, center))

        return candidates

    def _estimate_camera_shift(self, gray):
        points = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=160,
            qualityLevel=0.01,
            minDistance=12,
            blockSize=7,
        )
        if points is None or len(points) < 8:
            return (0.0, 0.0)

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20,
                0.03,
            ),
        )
        if next_points is None:
            return (0.0, 0.0)

        valid = status.ravel() == 1
        previous_points = points.reshape(-1, 2)[valid]
        vectors = next_points.reshape(-1, 2)[valid] - previous_points
        if len(vectors) < 8:
            return (0.0, 0.0)

        median = np.median(vectors, axis=0)
        errors = np.linalg.norm(vectors - median, axis=1)
        inliers = errors <= 2.5
        if inliers.sum() < max(8, int(len(vectors) * 0.6)):
            return (0.0, 0.0)

        inlier_points = previous_points[inliers]
        quadrants = {
            (int(x >= gray.shape[1] / 2), int(y >= gray.shape[0] / 2))
            for x, y in inlier_points
        }
        if len(quadrants) < 3:
            return (0.0, 0.0)

        return tuple(np.median(vectors[inliers], axis=0))
