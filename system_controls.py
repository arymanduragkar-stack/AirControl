"""
AirControl System Automation & Computer Controls Module
Provides reliable, smooth, and safe system execution on Windows 11:
cursor motion, clicks, scrolling, system volume, media playback, and screenshots.
"""

from __future__ import annotations
import ctypes
import logging
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger("AirControl.SystemControls")

# Windows Virtual Key Codes for multimedia & volume
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_EXTENDEDKEY = 0x0001


class SystemController:
    """
    Handles touchless computer control operations with smoothing,
    deadzone jitter reduction, and Windows native integration.
    """

    def __init__(
        self,
        sensitivity: float = 1.5,
        smoothing: float = 0.5,
        deadzone: int = 4,
        screenshots_dir: str = "screenshots",
    ):
        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.deadzone = deadzone
        self.screenshots_dir = Path(screenshots_dir)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)

        self.is_windows = platform.system().lower() == "windows"

        # Screen dimensions
        self.screen_width = 1920
        self.screen_height = 1080
        self._init_screen_size()

        # Smoothed cursor state
        self.curr_x: float = self.screen_width / 2.0
        self.curr_y: float = self.screen_height / 2.0
        self.has_previous_pos: bool = False

        # Last action timestamps for cooldowns
        self.last_click_time: float = 0.0
        self.last_volume_time: float = 0.0
        self.last_screenshot_time: float = 0.0
        self.last_media_time: float = 0.0

    def _init_screen_size(self) -> None:
        """Detect screen resolution using Windows API or fallback."""
        if self.is_windows:
            try:
                user32 = ctypes.windll.user32
                # Enable DPI awareness to get actual native screen dimensions
                try:
                    user32.SetProcessDPIAware()
                except Exception:
                    pass
                self.screen_width = user32.GetSystemMetrics(0)
                self.screen_height = user32.GetSystemMetrics(1)
                logger.info("Screen resolution detected: %dx%d", self.screen_width, self.screen_height)
                return
            except Exception as e:
                logger.warning("Could not read screen metrics via user32: %s", e)

        try:
            import pyautogui
            w, h = pyautogui.size()
            self.screen_width, self.screen_height = int(w), int(h)
        except Exception:
            self.screen_width, self.screen_height = 1920, 1080

    def reset_cursor_smoothing(self) -> None:
        """Reset historical smoothing state when hand tracking is lost or resumed."""
        self.has_previous_pos = False

    def update_cursor_position(
        self,
        norm_x: float,
        norm_y: float,
        active_box: Tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.80),
    ) -> Optional[Tuple[int, int]]:
        """
        Map normalized hand landmark coordinate (norm_x, norm_y in [0, 1])
        to screen coordinates with active bounding box, exponential smoothing,
        and deadzone jitter elimination.
        
        active_box defines the inner interaction area (min_x, min_y, max_x, max_y)
        so the user does not need to stretch their hand to the physical edge of the camera.
        """
        min_x, min_y, max_x, max_y = active_box
        # Normalize within interaction box
        clamped_x = max(min_x, min(max_x, norm_x))
        clamped_y = max(min_y, min(max_y, norm_y))

        rel_x = (clamped_x - min_x) / max(1e-4, (max_x - min_x))
        rel_y = (clamped_y - min_y) / max(1e-4, (max_y - min_y))

        # Target screen coordinates
        target_x = max(0, min(1, .5 + (rel_x - .5) * self.sensitivity)) * (self.screen_width - 1)
        target_y = max(0, min(1, .5 + (rel_y - .5) * self.sensitivity)) * (self.screen_height - 1)

        if not self.has_previous_pos:
            self.curr_x = target_x
            self.curr_y = target_y
            self.has_previous_pos = True
        else:
            # Exponential Moving Average (EMA) filter
            alpha = max(0.05, min(0.95, self.smoothing))
            smoothed_x = alpha * target_x + (1.0 - alpha) * self.curr_x
            smoothed_y = alpha * target_y + (1.0 - alpha) * self.curr_y

            # Deadzone check to eliminate cursor trembling
            dx = smoothed_x - self.curr_x
            dy = smoothed_y - self.curr_y
            dist_sq = dx * dx + dy * dy

            if dist_sq >= (self.deadzone * self.deadzone):
                self.curr_x = smoothed_x
                self.curr_y = smoothed_y

        # Clamp to screen dimensions
        final_x = max(0, min(self.screen_width - 1, int(self.curr_x)))
        final_y = max(0, min(self.screen_height - 1, int(self.curr_y)))

        # Move cursor
        self._set_mouse_pos(final_x, final_y)
        return (final_x, final_y)

    def _set_mouse_pos(self, x: int, y: int) -> None:
        """Fast low-overhead mouse position update."""
        if self.is_windows:
            try:
                ctypes.windll.user32.SetCursorPos(x, y)
                return
            except Exception as e:
                logger.debug("SetCursorPos failed: %s", e)

        try:
            import pyautogui
            pyautogui.moveTo(x, y, _pause=False)
        except Exception as e:
            logger.debug("pyautogui.moveTo failed: %s", e)

    def mouse_click(self, cooldown: float = 0.40) -> bool:
        """
        Execute left mouse click with cooldown to prevent duplicate clicks.
        """
        now = time.monotonic()
        if (now - self.last_click_time) < cooldown:
            return False

        self.last_click_time = now
        logger.info("Executing Left Mouse Click at (%d, %d)", int(self.curr_x), int(self.curr_y))

        if self.is_windows:
            try:
                user32 = ctypes.windll.user32
                MOUSEEVENTF_LEFTDOWN = 0x0002
                MOUSEEVENTF_LEFTUP = 0x0004
                user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                time.sleep(0.02)
                user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
                return True
            except Exception as e:
                logger.warning("Win32 mouse_event click failed: %s", e)

        try:
            import pyautogui
            pyautogui.click(_pause=False)
            return True
        except Exception as e:
            logger.error("Mouse click failed: %s", e)
            return False

    def scroll(self, amount: int) -> bool:
        """
        Scroll vertically. Positive amount scrolls UP, negative scrolls DOWN.
        """
        if self.is_windows:
            try:
                MOUSEEVENTF_WHEEL = 0x0800
                # Windows WHEEL_DELTA is 120
                wheel_delta = int(amount * 120)
                ctypes.windll.user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, wheel_delta, 0)
                return True
            except Exception as e:
                logger.debug("Win32 mouse scroll failed: %s", e)

        try:
            import pyautogui
            pyautogui.scroll(amount)
            return True
        except Exception as e:
            logger.error("Scroll failed: %s", e)
            return False

    def _send_virtual_key(self, vk_code: int) -> bool:
        """Send a virtual key press and release event on Windows."""
        if self.is_windows:
            try:
                user32 = ctypes.windll.user32
                user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY, 0)
                time.sleep(0.015)
                user32.keybd_event(vk_code, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
                return True
            except Exception as e:
                logger.error("Failed to emit virtual key 0x%X: %s", vk_code, e)
                return False
        return False

    def volume_up(self, cooldown: float = 0.18) -> bool:
        """Increase system volume by 1 step (2%)."""
        now = time.monotonic()
        if (now - self.last_volume_time) < cooldown:
            return False
        self.last_volume_time = now
        logger.info("Increasing System Volume (+)")

        if self._send_virtual_key(VK_VOLUME_UP):
            return True

        try:
            import pyautogui
            pyautogui.press("volumeup")
            return True
        except Exception as e:
            logger.error("Volume up failed: %s", e)
            return False

    def volume_down(self, cooldown: float = 0.18) -> bool:
        """Decrease system volume by 1 step (2%)."""
        now = time.monotonic()
        if (now - self.last_volume_time) < cooldown:
            return False
        self.last_volume_time = now
        logger.info("Decreasing System Volume (-)")

        if self._send_virtual_key(VK_VOLUME_DOWN):
            return True

        try:
            import pyautogui
            pyautogui.press("volumedown")
            return True
        except Exception as e:
            logger.error("Volume down failed: %s", e)
            return False

    def media_play_pause(self, cooldown: float = 1.0) -> bool:
        """Toggle media play/pause on Windows media players, Spotify, browsers."""
        now = time.monotonic()
        if (now - self.last_media_time) < cooldown:
            return False
        self.last_media_time = now
        logger.info("Toggling Media Play/Pause")

        if self._send_virtual_key(VK_MEDIA_PLAY_PAUSE):
            return True

        try:
            import pyautogui
            pyautogui.press("playpause")
            return True
        except Exception as e:
            logger.error("Media play/pause failed: %s", e)
            return False

    def capture_screenshot(self, cooldown: float = 1.5) -> Optional[str]:
        """
        Capture a full-screen screenshot and save it to the screenshots directory
        with an ISO-compliant unique timestamp.
        """
        now = time.monotonic()
        if (now - self.last_screenshot_time) < cooldown:
            return None
        self.last_screenshot_time = now

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        filename = f"aircontrol_shot_{timestamp_str}.png"
        filepath = self.screenshots_dir / filename

        try:
            # Use Pillow ImageGrab for fast native capture
            from PIL import ImageGrab
            screenshot = ImageGrab.grab()
            screenshot.save(filepath, format="PNG")
            logger.info("Screenshot successfully captured: %s", filepath)
            return str(filepath)
        except Exception as exc:
            logger.warning("Pillow ImageGrab failed: %s. Attempting pyautogui fallback.", exc)
            try:
                import pyautogui
                screenshot = pyautogui.screenshot()
                screenshot.save(filepath)
                logger.info("Screenshot captured via pyautogui: %s", filepath)
                return str(filepath)
            except Exception as err:
                logger.error("Screenshot capture failed completely: %s", err)
                return None
