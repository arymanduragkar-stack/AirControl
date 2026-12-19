"""
AirControl Gesture Recognition Module
Analyzes 21 MediaPipe hand landmarks using normalized geometric features,
finger extension tests, and fingertip distances to classify gestures reliably.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class GestureType(str, Enum):
    NONE = "none"
    OPEN_PALM = "open_palm"
    PEACE_SIGN = "peace_sign"
    THUMBS_UP = "thumbs_up"
    POINTING = "pointing"
    FIST = "fist"
    PINCH = "pinch"
    INDEX_MOVEMENT = "index_movement"
    TWO_FINGER_SCROLL = "two_finger_scroll"
    THREE_FINGER_TOGGLE = "three_finger_toggle"


@dataclass
class Point3D:
    x: float
    y: float
    z: float = 0.0

    @classmethod
    def from_landmark(cls, lm: Any) -> Point3D:
        """Construct Point3D from a landmark object or dict/tuple."""
        if hasattr(lm, "x") and hasattr(lm, "y"):
            z = getattr(lm, "z", 0.0)
            return cls(x=float(lm.x), y=float(lm.y), z=float(z))
        elif isinstance(lm, (list, tuple)):
            z = float(lm[2]) if len(lm) > 2 else 0.0
            return cls(x=float(lm[0]), y=float(lm[1]), z=z)
        elif isinstance(lm, dict):
            return cls(x=float(lm.get("x", 0.0)), y=float(lm.get("y", 0.0)), z=float(lm.get("z", 0.0)))
        raise ValueError(f"Cannot convert {type(lm)} to Point3D")


@dataclass
class GestureResult:
    gesture: GestureType
    confidence: float
    description: str
    action_name: str
    handedness: str = "Unknown"
    details: Dict[str, Any] = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


class GestureClassifier:
    """
    Robust geometric gesture classifier for MediaPipe hand landmarks.
    
    Landmark indexing (MediaPipe Hand):
    0: Wrist
    1: Thumb CMC,  2: Thumb MCP,  3: Thumb IP,  4: Thumb TIP
    5: Index MCP,  6: Index PIP,  7: Index DIP, 8: Index TIP
    9: Middle MCP, 10: Middle PIP,11: Middle DIP,12: Middle TIP
    13: Ring MCP,  14: Ring PIP,  15: Ring DIP, 16: Ring TIP
    17: Pinky MCP, 18: Pinky PIP, 19: Pinky DIP, 20: Pinky TIP
    """

    def __init__(self, pinch_threshold: float = 0.055):
        self.pinch_threshold = pinch_threshold

    @staticmethod
    def dist_2d(p1: Point3D, p2: Point3D) -> float:
        """Euclidean distance in normalized 2D camera coordinates."""
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    @staticmethod
    def dist_3d(p1: Point3D, p2: Point3D) -> float:
        """Euclidean distance in 3D camera coordinates."""
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)

    def extract_features(self, landmarks: List[Point3D]) -> Dict[str, Any]:
        """
        Extract scale-invariant geometric features from 21 landmarks.
        """
        if len(landmarks) < 21:
            return {}

        wrist = landmarks[0]
        middle_mcp = landmarks[9]

        # Palm scale is the distance from wrist to middle MCP
        # This provides scale invariance across distances from webcam
        palm_scale = self.dist_2d(wrist, middle_mcp)
        if palm_scale < 1e-4:
            palm_scale = 0.2  # sensible fallback

        # Distances from wrist to finger joints
        # Index
        d_wrist_idx_tip = self.dist_2d(wrist, landmarks[8])
        d_wrist_idx_pip = self.dist_2d(wrist, landmarks[6])
        d_wrist_idx_mcp = self.dist_2d(wrist, landmarks[5])

        # Middle
        d_wrist_mid_tip = self.dist_2d(wrist, landmarks[12])
        d_wrist_mid_pip = self.dist_2d(wrist, landmarks[10])
        d_wrist_mid_mcp = self.dist_2d(wrist, landmarks[9])

        # Ring
        d_wrist_rng_tip = self.dist_2d(wrist, landmarks[16])
        d_wrist_rng_pip = self.dist_2d(wrist, landmarks[14])
        d_wrist_rng_mcp = self.dist_2d(wrist, landmarks[13])

        # Pinky
        d_wrist_pnk_tip = self.dist_2d(wrist, landmarks[20])
        d_wrist_pnk_pip = self.dist_2d(wrist, landmarks[18])
        d_wrist_pnk_mcp = self.dist_2d(wrist, landmarks[17])

        # Thumb
        d_wrist_thb_tip = self.dist_2d(wrist, landmarks[4])
        d_wrist_thb_ip = self.dist_2d(wrist, landmarks[3])
        d_wrist_thb_mcp = self.dist_2d(wrist, landmarks[2])
        d_thb_tip_idx_mcp = self.dist_2d(landmarks[4], landmarks[5])

        # Fingertip extension flags (invariant to rotation & camera angle)
        # An extended finger's tip is significantly further from the wrist than its PIP & MCP
        index_extended = (d_wrist_idx_tip > d_wrist_idx_pip * 1.15) and (d_wrist_idx_tip > d_wrist_idx_mcp * 1.30)
        middle_extended = (d_wrist_mid_tip > d_wrist_mid_pip * 1.15) and (d_wrist_mid_tip > d_wrist_mid_mcp * 1.30)
        ring_extended = (d_wrist_rng_tip > d_wrist_rng_pip * 1.12) and (d_wrist_rng_tip > d_wrist_rng_mcp * 1.25)
        pinky_extended = (d_wrist_pnk_tip > d_wrist_pnk_pip * 1.12) and (d_wrist_pnk_tip > d_wrist_pnk_mcp * 1.25)

        # Thumb extension: tip is far from wrist and not folded into palm
        thumb_extended = (d_wrist_thb_tip > 0.95 * palm_scale) and (d_thb_tip_idx_mcp > 0.45 * palm_scale)

        # Pinch distance between thumb tip (4) and index tip (8)
        pinch_distance = self.dist_2d(landmarks[4], landmarks[8])

        # Distance between index tip (8) and middle tip (12)
        idx_mid_tip_dist = self.dist_2d(landmarks[8], landmarks[12])

        # Upward orientation check for thumb (landmark y is smaller near top of frame)
        # Thumb tip is substantially above thumb IP and MCP
        thumb_pointing_up = (
            (landmarks[4].y < landmarks[3].y)
            and (landmarks[3].y < landmarks[2].y)
            and ((landmarks[2].y - landmarks[4].y) > 0.10 * palm_scale)
        )

        return {
            "palm_scale": palm_scale,
            "thumb_extended": thumb_extended,
            "index_extended": index_extended,
            "middle_extended": middle_extended,
            "ring_extended": ring_extended,
            "pinky_extended": pinky_extended,
            "pinch_distance": pinch_distance,
            "idx_mid_tip_dist": idx_mid_tip_dist,
            "thumb_pointing_up": thumb_pointing_up,
            "d_wrist_thb_tip": d_wrist_thb_tip,
        }

    def classify(
        self,
        raw_landmarks: Any,
        handedness: str = "Right",
        mouse_mode_active: bool = False,
    ) -> GestureResult:
        """
        Classifies the hand gesture from 21 landmarks.
        """
        if raw_landmarks is None:
            return GestureResult(
                gesture=GestureType.NONE,
                confidence=0.0,
                description="No Hand Detected",
                action_name="Suspended",
                handedness=handedness,
            )

        try:
            source = raw_landmarks.landmark if hasattr(raw_landmarks, 'landmark') else raw_landmarks
            points = [Point3D.from_landmark(lm) for lm in source]
        except (TypeError, ValueError, KeyError, IndexError, OverflowError):
            points = []
        if any(not all(math.isfinite(v) for v in (p.x, p.y, p.z)) for p in points):
            points = []
        if len(points) != 21:
            return GestureResult(
                gesture=GestureType.NONE,
                confidence=0.0,
                description="Insufficient Landmarks",
                action_name="Suspended",
                handedness=handedness,
            )

        feat = self.extract_features(points)
        if self.dist_2d(points[0], points[9]) < .01:
            return GestureResult(GestureType.NONE, 0., "Degenerate landmarks", "Standby", handedness)
        palm_scale = feat["palm_scale"]
        pinch_dist = feat["pinch_distance"]
        pinch_thresh = self.pinch_threshold * (palm_scale / 0.25)
        # Clamp pinch threshold to a sensible normalized range
        pinch_thresh = max(0.035, min(0.09, pinch_thresh))

        thb_ext = feat["thumb_extended"]
        idx_ext = feat["index_extended"]
        mid_ext = feat["middle_extended"]
        rng_ext = feat["ring_extended"]
        pnk_ext = feat["pinky_extended"]
        thumb_up = feat["thumb_pointing_up"]
        idx_mid_dist = feat["idx_mid_tip_dist"]

        extended_count = sum([idx_ext, mid_ext, rng_ext, pnk_ext])

        # -------------------------------------------------------------
        # 1. FIST & THUMBS UP: When all 4 fingers are curled (extended_count == 0)
        # -------------------------------------------------------------
        if extended_count == 0:
            if thumb_up and feat["d_wrist_thb_tip"] > 0.85 * palm_scale:
                return GestureResult(
                    gesture=GestureType.THUMBS_UP,
                    confidence=0.92,
                    description="Thumbs Up",
                    action_name="Volume Up (+)",
                    handedness=handedness,
                    details={"thumb_up": True},
                )
            if not thb_ext:
                return GestureResult(
                    gesture=GestureType.FIST,
                    confidence=0.95,
                    description="Fist (Neutral)",
                    action_name="Standby / Stop Commands",
                    handedness=handedness,
                )

        # -------------------------------------------------------------
        # 2. PINCH GESTURE: Thumb tip (4) and Index tip (8) touch
        # Requires Index finger to be extended toward the thumb
        # -------------------------------------------------------------
        if pinch_dist < pinch_thresh and idx_ext and not rng_ext and not pnk_ext:
            conf = min(1.0, max(0.6, 1.0 - (pinch_dist / pinch_thresh) * 0.4))
            return GestureResult(
                gesture=GestureType.PINCH,
                confidence=conf,
                description="Pinch Gesture (Thumb + Index)",
                action_name="Left Mouse Click",
                handedness=handedness,
                details={"pinch_distance": pinch_dist, "threshold": pinch_thresh},
            )

        # -------------------------------------------------------------
        # 4. THREE FINGERS: Index, Middle, Ring extended; Pinky curled
        # Action: Toggle Mouse Control
        # -------------------------------------------------------------
        if idx_ext and mid_ext and rng_ext and not pnk_ext:
            return GestureResult(
                gesture=GestureType.THREE_FINGER_TOGGLE,
                confidence=0.90,
                description="Three Fingers Extended",
                action_name="Toggle Mouse Control",
                handedness=handedness,
            )

        # -------------------------------------------------------------
        # 5. TWO-FINGER SCROLL vs PEACE SIGN:
        # Both have Index & Middle extended, Ring & Pinky curled.
        # Robust differentiator:
        # - Peace Sign: Fingers spread apart in 'V' shape (idx_mid_dist >= 0.30 * palm_scale)
        # - Two-Finger Scroll: Fingers held close together in parallel (idx_mid_dist < 0.30 * palm_scale)
        # -------------------------------------------------------------
        if idx_ext and mid_ext and not rng_ext and not pnk_ext:
            v_spread_threshold = 0.28 * palm_scale
            if idx_mid_dist >= v_spread_threshold:
                return GestureResult(
                    gesture=GestureType.PEACE_SIGN,
                    confidence=0.92,
                    description="Peace Sign (V Shape)",
                    action_name="Capture Screenshot",
                    handedness=handedness,
                    details={"spread_dist": idx_mid_dist, "threshold": v_spread_threshold},
                )
            else:
                return GestureResult(
                    gesture=GestureType.TWO_FINGER_SCROLL,
                    confidence=0.88,
                    description="Two Fingers Parallel",
                    action_name="Vertical Scroll",
                    handedness=handedness,
                    details={"spread_dist": idx_mid_dist, "threshold": v_spread_threshold},
                )

        # -------------------------------------------------------------
        # 6. OPEN PALM: All 5 fingers extended
        # Action: Toggle Media Play/Pause
        # -------------------------------------------------------------
        if extended_count == 4 and thb_ext:
            return GestureResult(
                gesture=GestureType.OPEN_PALM,
                confidence=0.96,
                description="Open Palm",
                action_name="Toggle Media Play/Pause",
                handedness=handedness,
            )

        # -------------------------------------------------------------
        # 7. POINTING WITH INDEX FINGER:
        # Index extended, Middle, Ring, Pinky curled.
        # When mouse control is active, this also guides cursor motion.
        # Action: Decrease Volume (or Move Cursor if mouse mode enabled)
        # -------------------------------------------------------------
        if idx_ext and not mid_ext and not rng_ext and not pnk_ext:
            if mouse_mode_active:
                action_name = "Move Mouse Cursor"
                gesture_type = GestureType.INDEX_MOVEMENT
                desc = "Index Pointing (Cursor Tracking)"
            else:
                action_name = "Volume Down (-)"
                gesture_type = GestureType.POINTING
                desc = "Pointing with Index Finger"

            return GestureResult(
                gesture=gesture_type,
                confidence=0.91,
                description=desc,
                action_name=action_name,
                handedness=handedness,
                details={"index_tip": (points[8].x, points[8].y)},
            )

        # Fallback / Ambiguous hand pose
        return GestureResult(
            gesture=GestureType.NONE,
            confidence=0.3,
            description="Ambiguous / Transition Gesture",
            action_name="Standby",
            handedness=handedness,
        )
