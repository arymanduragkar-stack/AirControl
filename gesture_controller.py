"""
AirControl Gesture Controller & State Machine Module
Coordinates gesture recognition with system automation, enforcing stability time,
cooldown periods, rate limiting, and master safety interlocks.
"""

from __future__ import annotations
import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from config import AppConfig
from gesture_recognition import GestureClassifier, GestureResult, GestureType, Point3D
from system_controls import SystemController

logger = logging.getLogger("AirControl.Controller")


@dataclass
class ActionLogEntry:
    timestamp: str
    gesture_name: str
    action_description: str
    success: bool
    details: str = ""


class GestureController:
    """
    Main orchestration engine connecting vision detection with system control.
    """

    def __init__(self, config: AppConfig, system_controller: Optional[SystemController] = None):
        self.config = config
        self.system = system_controller or SystemController(
            sensitivity=config.mouse_sensitivity,
            smoothing=config.cursor_smoothing,
            deadzone=config.mouse_deadzone,
            screenshots_dir=config.screenshots_dir,
        )
        self.classifier = GestureClassifier(pinch_threshold=config.pinch_threshold)

        # State tracking
        self.current_candidate: GestureType = GestureType.NONE
        self.candidate_start_time: float = 0.0
        self.active_gesture: GestureType = GestureType.NONE

        # Scrolling tracking
        self.last_scroll_y: Optional[float] = None
        self.last_scroll_time: float = 0.0

        # Action history (max 50 recent events)
        self.history: Deque[ActionLogEntry] = deque(maxlen=50)

        # UI callback notifications
        self.on_action_executed: Optional[Callable[[ActionLogEntry], None]] = None
        self.on_state_changed: Optional[Callable[[], None]] = None

    def update_config(self, config: AppConfig) -> None:
        """Apply updated configuration parameters."""
        self.config = config
        self.system.sensitivity = config.mouse_sensitivity
        self.system.smoothing = config.cursor_smoothing
        self.system.deadzone = config.mouse_deadzone
        self.classifier.pinch_threshold = config.pinch_threshold

    def emergency_stop(self) -> None:
        """Immediate kill-switch disabling all system controls."""
        self.config.system_controls_enabled = False
        self.config.mouse_control_enabled = False
        self.system.reset_cursor_smoothing()
        self.reset_tracking()
        logger.warning("EMERGENCY STOP TRIGGERED: All touchless controls suspended.")
        self._record_action("EMERGENCY_STOP", "All controls immediately suspended", True)

    def reset_tracking(self):
        self.current_candidate = self.active_gesture = GestureType.NONE
        self.candidate_start_time = time.monotonic()
        self.last_scroll_y = None
        self.system.reset_cursor_smoothing()

    def toggle_system_controls(self, enable: Optional[bool] = None) -> bool:
        """Toggle or explicitly set master control switch."""
        if enable is None:
            self.config.system_controls_enabled = not self.config.system_controls_enabled
        else:
            self.config.system_controls_enabled = bool(enable)

        self.reset_tracking()
        status_str = "ENABLED" if self.config.system_controls_enabled else "DISABLED"
        logger.info("Master Touchless Control switch set to: %s", status_str)
        self._record_action("MASTER_SWITCH", f"Touchless Controls {status_str}", True)
        if self.on_state_changed:
            self.on_state_changed()
        return self.config.system_controls_enabled

    def toggle_mouse_control(self, enable: Optional[bool] = None) -> bool:
        """Toggle mouse tracking mode."""
        if enable is None:
            self.config.mouse_control_enabled = not self.config.mouse_control_enabled
        else:
            self.config.mouse_control_enabled = bool(enable)

        self.system.reset_cursor_smoothing()
        state_str = "ENABLED" if self.config.mouse_control_enabled else "DISABLED"
        logger.info("Mouse Control toggled to: %s", state_str)
        self._record_action("MOUSE_TOGGLE", f"Mouse Control {state_str}", True)
        if self.on_state_changed:
            self.on_state_changed()
        return self.config.mouse_control_enabled

    def _record_action(self, gesture_name: str, desc: str, success: bool, details: str = "") -> None:
        """Store action in history log and trigger listener."""
        ts_str = time.strftime("%H:%M:%S")
        entry = ActionLogEntry(
            timestamp=ts_str,
            gesture_name=gesture_name,
            action_description=desc,
            success=success,
            details=details,
        )
        self.history.appendleft(entry)
        if self.on_action_executed:
            try:
                self.on_action_executed(entry)
            except Exception as e:
                logger.debug("Error in on_action_executed callback: %s", e)

    def process_hand_data(
        self,
        hand_landmarks: Optional[Any],
        handedness: str = "Right",
    ) -> Tuple[GestureResult, float]:
        """
        Main tick method: classifies gesture, evaluates temporal stability,
        and safely invokes computer automation actions.
        
        Returns:
            Tuple[GestureResult, stability_ratio (0.0 to 1.0)]
        """
        now = time.monotonic()

        if hand_landmarks is None:
            # No hand visible - safely suspend commands
            self.reset_tracking()
            res = GestureResult(
                gesture=GestureType.NONE,
                confidence=0.0,
                description="No Hand Detected",
                action_name="Suspended",
                handedness=handedness,
            )
            return res, 0.0

        # Run geometric classifier
        result = self.classifier.classify(
            raw_landmarks=hand_landmarks,
            handedness=handedness,
            mouse_mode_active=self.config.mouse_control_enabled,
        )

        detected_gesture = result.gesture

        # Check if individual gesture is disabled in config
        if not self.config.enabled_gestures.get(detected_gesture.value, True):
            self.reset_tracking()
            return result, 0.0

        if detected_gesture == GestureType.NONE:
            self.reset_tracking()
            return result, 0.0
        if detected_gesture != GestureType.TWO_FINGER_SCROLL:
            self.last_scroll_y = None
        if detected_gesture != GestureType.INDEX_MOVEMENT:
            self.system.reset_cursor_smoothing()

        # Temporal stability filtering
        if detected_gesture == self.current_candidate:
            duration = now - self.candidate_start_time
        else:
            self.current_candidate = detected_gesture
            self.candidate_start_time = now
            duration = 0.0

        req_duration = self.config.gesture_stability_duration
        stability_ratio = min(1.0, duration / max(0.01, req_duration))

        # Check master safety interlock
        if not self.config.system_controls_enabled:
            # Control is disabled; classification and visual HUD work, but no system actions occur
            return result, stability_ratio

        # Continuous vs Discrete Action execution
        if stability_ratio >= 1.0:
            self._execute_gesture_action(detected_gesture, result, hand_landmarks)

        return result, stability_ratio

    def _execute_gesture_action(
        self,
        gesture: GestureType,
        result: GestureResult,
        hand_landmarks: Any,
    ) -> None:
        """Safely dispatches actions to SystemController."""
        now = time.monotonic()

        # 1. MOUSE CURSOR MOVEMENT (Continuous)
        if gesture != GestureType.TWO_FINGER_SCROLL:
            self.last_scroll_y = None

        if gesture == GestureType.INDEX_MOVEMENT and self.config.mouse_control_enabled:
            # Track index fingertip (landmark 8)
            lm_list = [lm for lm in hand_landmarks]
            if len(lm_list) > 8:
                idx_lm = Point3D.from_landmark(lm_list[8])
                x, y = idx_lm.x, idx_lm.y
                self.system.update_cursor_position(x, y)

        # 2. PINCH - LEFT CLICK (Discrete with cooldown)
        elif gesture == GestureType.PINCH:
            if self.config.mouse_control_enabled and self.active_gesture != GestureType.PINCH:
                success = self.system.mouse_click(cooldown=self.config.click_cooldown)
                if success:
                    self.active_gesture = GestureType.PINCH
                    self._record_action("PINCH", "Left Mouse Click", True)

        # 3. OPEN PALM - MEDIA PLAY/PAUSE (Discrete edge-triggered)
        elif gesture == GestureType.OPEN_PALM:
            if self.active_gesture != GestureType.OPEN_PALM:
                success = self.system.media_play_pause(cooldown=self.config.gesture_cooldown)
                if success:
                    self.active_gesture = GestureType.OPEN_PALM
                    self._record_action("OPEN_PALM", "Toggled Media Play/Pause", True)

        # 4. PEACE SIGN - SCREENSHOT (Discrete edge-triggered)
        elif gesture == GestureType.PEACE_SIGN:
            if self.active_gesture != GestureType.PEACE_SIGN:
                path = self.system.capture_screenshot(cooldown=self.config.gesture_cooldown)
                if path:
                    self.active_gesture = GestureType.PEACE_SIGN
                    self._record_action("PEACE_SIGN", "Captured Screenshot", True, Path(path).name)

        # 5. THUMBS UP - VOLUME UP (Rate-limited discrete/continuous)
        elif gesture == GestureType.THUMBS_UP:
            success = self.system.volume_up(cooldown=self.config.volume_cooldown)
            if success:
                self._record_action("THUMBS_UP", "Increased Volume (+)", True)

        # 6. POINTING - VOLUME DOWN (Rate-limited discrete/continuous when mouse mode OFF)
        elif gesture == GestureType.POINTING and not self.config.mouse_control_enabled:
            success = self.system.volume_down(cooldown=self.config.volume_cooldown)
            if success:
                self._record_action("POINTING", "Decreased Volume (-)", True)

        # 7. TWO-FINGER SCROLL (Continuous vertical motion tracking)
        elif gesture == GestureType.TWO_FINGER_SCROLL:
            lm_list = [lm for lm in hand_landmarks]
            if len(lm_list) > 12:
                # Use midpoint of index and middle fingertips
                p8_y = Point3D.from_landmark(lm_list[8]).y
                p12_y = Point3D.from_landmark(lm_list[12]).y
                mid_y = (p8_y + p12_y) / 2.0

                if self.last_scroll_y is not None:
                    delta_y = mid_y - self.last_scroll_y
                    # Normalized threshold for scroll initiation
                    if abs(delta_y) > 0.015 and (now - self.last_scroll_time) > 0.08:
                        # Moving hand UP (y decreases) scrolls UP; moving hand DOWN (y increases) scrolls DOWN
                        scroll_direction = 1 if delta_y < 0 else -1
                        scroll_amount = int(scroll_direction * self.config.scroll_speed)
                        if self.system.scroll(scroll_amount):
                            self.last_scroll_time = now
                            self.last_scroll_y = mid_y
                            direction_str = "UP" if scroll_direction > 0 else "DOWN"
                            self._record_action("SCROLL", f"Scrolled {direction_str}", True)
                else:
                    self.last_scroll_y = mid_y

        # 8. THREE FINGER GESTURE - TOGGLE MOUSE CONTROL (Discrete edge-triggered)
        elif gesture == GestureType.THREE_FINGER_TOGGLE:
            if self.active_gesture != GestureType.THREE_FINGER_TOGGLE:
                now_state = self.toggle_mouse_control()
                self.active_gesture = GestureType.THREE_FINGER_TOGGLE

        # 9. FIST - NEUTRAL STANDBY
        elif gesture == GestureType.FIST:
            self.active_gesture = GestureType.FIST
            self.system.reset_cursor_smoothing()
            self.last_scroll_y = None

        # Reset active gesture lock when gesture changes away
        if gesture not in [GestureType.OPEN_PALM, GestureType.PEACE_SIGN, GestureType.THREE_FINGER_TOGGLE, GestureType.PINCH]:
            self.active_gesture = gesture
