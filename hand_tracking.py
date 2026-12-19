"""
AirControl Hand Tracking Module
Integrates MediaPipe Hand Landmark detection (supporting both MediaPipe Tasks API
and legacy MediaPipe Solutions API) with high-tech visual annotations,
bounding box extraction, and tracking state reporting.
"""

from __future__ import annotations
import logging
import math
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

logger = logging.getLogger("AirControl.HandTracking")

# MediaPipe connections list for the 21 hand landmarks
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (13, 17), (17, 18), (18, 19), (19, 20),
    # Palm Base
    (0, 17)
]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


@dataclass
class HandLandmarkData:
    """Encapsulates processed hand landmark data for one detected hand."""
    landmarks_norm: List[Tuple[float, float, float]]
    landmarks_px: List[Tuple[int, int, int]]
    handedness: str
    score: float
    bbox: Tuple[int, int, int, int]  # (min_x, min_y, max_x, max_y)
    palm_center: Tuple[float, float]
    index_tip: Tuple[float, float]
    thumb_tip: Tuple[float, float]
    middle_tip: Tuple[float, float]


@dataclass
class HandTrackingResult:
    """Result of tracking on a single frame."""
    hands: List[HandLandmarkData] = field(default_factory=list)
    hand_count: int = 0
    annotated_frame: Any = None
    status_message: str = "Idle"
    fps: float = 0.0


class HandTracker:
    """
    Wrapper for MediaPipe Hands with sleek visual overlays,
    fault tolerance, and dynamic configuration updates.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.70,
        min_tracking_confidence: float = 0.60,
    ):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.last_error = ""
        self._backend = "none"  # "tasks", "solutions", or "none"
        self._landmarker = None
        self._legacy_hands = None
        self._is_initialized = False


    def _ensure_model_file(self) -> Path:
        """Ensure hand_landmarker.task model is present locally."""
        model_dir = Path(__file__).resolve().parent / "assets"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "hand_landmarker.task"

        if not model_path.exists() or model_path.stat().st_size < 1000:
            raise FileNotFoundError("Missing assets/hand_landmarker.task. Run: python main.py --setup-model")
        return model_path

    def initialize(self):
        """Initialize on the processing thread, only for live mode."""
        return self._is_initialized or self._initialize_pipeline()

    def _initialize_pipeline(self) -> bool:
        """Initialize MediaPipe via Tasks API or Solutions fallback."""
        try:
            import mediapipe as mp

            # 1. Try MediaPipe Tasks API (modern, v0.10+ and v1.x+)
            if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
                try:
                    from mediapipe.tasks import python as mp_python
                    from mediapipe.tasks.python import vision as mp_vision

                    model_path = self._ensure_model_file()
                    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
                    options = mp_vision.HandLandmarkerOptions(
                        base_options=base_options,
                        running_mode=mp_vision.RunningMode.IMAGE,
                        num_hands=self.max_num_hands,
                        min_hand_detection_confidence=self.min_detection_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
                    self.last_error = ""
                    self._backend = "tasks"
                    self._is_initialized = True
                    logger.info("MediaPipe Tasks HandLandmarker pipeline initialized successfully.")
                    return True
                except Exception as task_err:
                    self.last_error = str(task_err)
                    logger.warning("Tasks API initialization error: %s. Attempting solutions API.", task_err)

            # 2. Try MediaPipe Solutions API (v0.9.x / legacy)
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self._legacy_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self.last_error = ""
                self._backend = "solutions"
                self._is_initialized = True
                logger.info("MediaPipe Solutions Hands pipeline initialized successfully.")
                return True

            logger.error("No compatible MediaPipe backend available.")
            self.last_error = self.last_error or "No compatible MediaPipe backend available"
            self._is_initialized = False
            return False

        except Exception as exc:
            self.last_error = str(exc)
            logger.error("Failed to initialize MediaPipe: %s", exc)
            self._is_initialized = False
            return False

    def update_config(self, min_detection_confidence: float, min_tracking_confidence: float) -> None:
        """Update detection thresholds dynamically."""
        if (
            abs(self.min_detection_confidence - min_detection_confidence) > 0.01
            or abs(self.min_tracking_confidence - min_tracking_confidence) > 0.01
        ):
            self.min_detection_confidence = min_detection_confidence
            self.min_tracking_confidence = min_tracking_confidence
            self.close()
            self._initialize_pipeline()

    def process_frame(
        self,
        frame: Any,
        draw_landmarks: bool = True,
        mirror: bool = True,
    ) -> Tuple[HandTrackingResult, Any]:
        """
        Process a single BGR camera frame and return tracking results along with annotated frame.
        """
        import cv2

        if frame is None:
            return HandTrackingResult(status_message="No Frame"), None

        # Apply mirroring if requested
        display_frame = cv2.flip(frame, 1) if mirror else frame.copy()
        height, width, _ = display_frame.shape

        if not self._is_initialized:
            cv2.putText(
                display_frame,
                "Hand Tracking Initializing...",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            return HandTrackingResult(status_message=self.last_error or "Tracker unavailable"), display_frame

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

        raw_hands_list = []
        raw_handedness_list = []

        try:
            if self._backend == "tasks" and self._landmarker is not None:
                import mediapipe as mp
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                detection = self._landmarker.detect(mp_image)
                if detection.hand_landmarks:
                    raw_hands_list = detection.hand_landmarks
                if detection.handedness:
                    raw_handedness_list = detection.handedness
            elif self._backend == "solutions" and self._legacy_hands is not None:
                rgb_frame.flags.writeable = False
                res = self._legacy_hands.process(rgb_frame)
                if res.multi_hand_landmarks:
                    raw_hands_list = res.multi_hand_landmarks
                if res.multi_handedness:
                    raw_handedness_list = res.multi_handedness
        except Exception as err:
            logger.error("Error during hand detection: %s", err)
            return HandTrackingResult(status_message=f"Process Error: {err}"), display_frame

        detected_hands: List[HandLandmarkData] = []

        if raw_hands_list:
            for idx, hand_lms in enumerate(raw_hands_list):
                # Handedness extraction
                handedness = "Right"
                score = 0.90

                if idx < len(raw_handedness_list):
                    entry = raw_handedness_list[idx]
                    if hasattr(entry, "classification"):
                        entry = entry.classification[0]
                    if isinstance(entry, list) and len(entry) > 0:
                        entry = entry[0]
                    label = getattr(entry, "category_name", getattr(entry, "label", "Right"))
                    score = getattr(entry, "score", 0.90)

                    # Solutions assumes mirrored input; Tasks labels raw handedness.
                    swap = (self._backend == "solutions" and not mirror) or (self._backend == "tasks" and mirror)
                    handedness = ("Right" if label == "Left" else "Left") if swap else label

                norm_list: List[Tuple[float, float, float]] = []
                px_list: List[Tuple[int, int, int]] = []
                x_coords: List[int] = []
                y_coords: List[int] = []

                # Handle landmarks from Tasks (list of NormalizedLandmark) or Solutions
                lms_iterable = hand_lms.landmark if hasattr(hand_lms, "landmark") else hand_lms
                for lm in lms_iterable:
                    norm_list.append((float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))))
                    px_x = int(lm.x * width)
                    px_y = int(lm.y * height)
                    px_z = int(getattr(lm, "z", 0.0) * width)
                    px_list.append((px_x, px_y, px_z))
                    x_coords.append(px_x)
                    y_coords.append(px_y)

                # Bounding box
                min_x = max(0, min(x_coords) - 15)
                min_y = max(0, min(y_coords) - 15)
                max_x = min(width - 1, max(x_coords) + 15)
                max_y = min(height - 1, max(y_coords) + 15)
                bbox = (min_x, min_y, max_x, max_y)

                palm_cx = (norm_list[0][0] + norm_list[9][0]) / 2.0
                palm_cy = (norm_list[0][1] + norm_list[9][1]) / 2.0

                hand_data = HandLandmarkData(
                    landmarks_norm=norm_list,
                    landmarks_px=px_list,
                    handedness=handedness,
                    score=score,
                    bbox=bbox,
                    palm_center=(palm_cx, palm_cy),
                    index_tip=(norm_list[8][0], norm_list[8][1]),
                    thumb_tip=(norm_list[4][0], norm_list[4][1]),
                    middle_tip=(norm_list[12][0], norm_list[12][1]),
                )
                detected_hands.append(hand_data)

                # Draw high-tech sleek annotations on display_frame
                if draw_landmarks:
                    self._draw_futuristic_landmarks(display_frame, px_list, bbox, handedness, score)

        status_msg = f"{len(detected_hands)} Hand(s) Tracked" if detected_hands else "Searching for Hand..."
        tracking_result = HandTrackingResult(
            hands=detected_hands,
            hand_count=len(detected_hands),
            annotated_frame=display_frame,
            status_message=status_msg,
        )
        return tracking_result, display_frame

    def _draw_futuristic_landmarks(
        self,
        frame: Any,
        px_list: List[Tuple[int, int, int]],
        bbox: Tuple[int, int, int, int],
        handedness: str,
        score: float,
    ) -> None:
        """
        Renders a futuristic cyber-themed hand overlay with glowing connections,
        knuckle nodes, fingertip highlights, and bounding box brackets.
        """
        import cv2

        CYAN = (212, 182, 6)       # #06B6D4 in BGR
        VIOLET = (246, 92, 139)    # #8B5CF6 in BGR
        EMERALD = (129, 185, 16)   # #10B981 in BGR
        AMBER = (11, 158, 245)     # #F59E0B in BGR
        WHITE = (255, 255, 255)
        DARK_SLATE = (43, 30, 24)  # #181E2B in BGR

        min_x, min_y, max_x, max_y = bbox
        corner_len = 20
        thick = 2

        # Draw sleek corner brackets for bounding box
        cv2.line(frame, (min_x, min_y), (min_x + corner_len, min_y), CYAN, thick)
        cv2.line(frame, (min_x, min_y), (min_x, min_y + corner_len), CYAN, thick)
        cv2.line(frame, (max_x, min_y), (max_x - corner_len, min_y), CYAN, thick)
        cv2.line(frame, (max_x, min_y), (max_x, min_y + corner_len), CYAN, thick)
        cv2.line(frame, (min_x, max_y), (min_x + corner_len, max_y), CYAN, thick)
        cv2.line(frame, (min_x, max_y), (min_x, max_y - corner_len), CYAN, thick)
        cv2.line(frame, (max_x, max_y), (max_x - corner_len, max_y), CYAN, thick)
        cv2.line(frame, (max_x, max_y), (max_x, max_y - corner_len), CYAN, thick)

        # Badge label
        label = f"{handedness} ({int(score * 100)}%)"
        cv2.putText(
            frame,
            label,
            (min_x + 5, max(18, min_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            CYAN,
            1,
            cv2.LINE_AA,
        )

        # Draw connections (bones)
        for start_idx, end_idx in HAND_CONNECTIONS:
            pt1 = (px_list[start_idx][0], px_list[start_idx][1])
            pt2 = (px_list[end_idx][0], px_list[end_idx][1])
            cv2.line(frame, pt1, pt2, DARK_SLATE, 4, cv2.LINE_AA)
            cv2.line(frame, pt1, pt2, CYAN, 2, cv2.LINE_AA)

        # Draw knuckle nodes
        for i, (px, py, _) in enumerate(px_list):
            if i in [4, 8, 12, 16, 20]:
                color = AMBER if i == 8 else (EMERALD if i == 4 else VIOLET)
                cv2.circle(frame, (px, py), 7, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 9, WHITE, 1, cv2.LINE_AA)
            elif i == 0:
                cv2.circle(frame, (px, py), 6, VIOLET, -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (px, py), 4, CYAN, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 5, WHITE, 1, cv2.LINE_AA)

    def close(self) -> None:
        """Release MediaPipe resources safely."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception as e:
                logger.debug("Error closing landmarker: %s", e)
            self._landmarker = None

        if self._legacy_hands is not None:
            try:
                self._legacy_hands.close()
            except Exception as e:
                logger.debug("Error closing legacy hands: %s", e)
            self._legacy_hands = None

        self._is_initialized = False
