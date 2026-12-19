"""Owns hardware on one processing thread; serializes UI changes and actions."""
import logging
import threading
import time
from pathlib import Path
from camera import CameraManager
from config import load_config, save_config
from gesture_controller import GestureController
from gesture_recognition import GestureType
from hand_tracking import HandTracker
from system_controls import SystemController
from simulation import POSES, render_demo

logger = logging.getLogger(__name__)

class Runtime:
    def __init__(self, root):
        self.root = Path(root)
        self.config = load_config(root)
        self.lock = threading.RLock()
        c = self.config
        self.controller = GestureController(c, SystemController(c.mouse_sensitivity,
            c.cursor_smoothing, c.mouse_deadzone, str(self.root/c.screenshots_dir)))
        self.camera = self._camera()
        self.tracker = None
        self.mode = 'demo'
        self.demo_pose = 'auto'
        self.demo_started = time.monotonic()
        self.jpeg = b''
        self.error = ''
        self.state = {'description':'Ready', 'gesture':'none', 'confidence':0, 'stability':0,
                      'hand_count':0, 'fps':0, 'latency_ms':0}
        self._stop = threading.Event()
        self._thread = None
        self._camera_requested = False
        self._reconfigure = False

    def _camera(self):
        c = self.config
        return CameraManager(c.camera_index,c.camera_width,c.camera_height,c.fps_limit)

    def start(self, mode='demo'):
        with self.lock:
            self.set_mode(mode)
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name='AirControlCV', daemon=True)
            self._thread.start()

    def set_mode(self, mode):
        if mode not in ('demo','live'):
            raise ValueError('Mode must be demo or live')
        with self.lock:
            self.controller.emergency_stop()
            self.mode = mode
            self.error = ''
            self.jpeg = b''
            self.state.update(gesture='none', description='Switching mode', confidence=0, stability=0, hand_count=0, fps=0)
            self.demo_started = time.monotonic()
            self._camera_requested = mode == 'live'
            self._reconfigure = True

    def snapshot(self):
        with self.lock:
            return {**self.state, 'mode':self.mode, 'demo_pose': self.demo_pose,
                    'controls_enabled':self.config.system_controls_enabled,
                    'mouse_enabled':self.config.mouse_control_enabled,
                    'camera_running':self.camera.is_running, 'error':self.error,
                    'worker_running':bool(self._thread and self._thread.is_alive()),
                    'tracker_ready':bool(self.tracker and self.tracker._is_initialized)}

    def history(self):
        from dataclasses import asdict
        with self.lock:
            return [asdict(row) for row in self.controller.history]

    def settings(self, patch):
        with self.lock:
            # Arming has a separate interlock. Do not allow it via persisted settings.
            if set(patch) & {'system_controls_enabled','mouse_control_enabled'}:
                raise ValueError('Use the control switches to arm controls')
            updated = self.config.updated(patch)
            save_config(updated, self.root)
            hardware_fields = ('camera_index','camera_width','camera_height','fps_limit',
                               'max_num_hands','detection_confidence','tracking_confidence')
            restart = any(getattr(updated,k) != getattr(self.config,k) for k in hardware_fields)
            self.config = updated
            self.controller.update_config(updated)
            self.controller.system.screenshots_dir = self.root / updated.screenshots_dir
            self.controller.system.screenshots_dir.mkdir(parents=True, exist_ok=True)
            self.controller.reset_tracking()
            if restart:
                self.controller.emergency_stop()
                self._reconfigure = True
            return updated.to_dict()

    def arm(self, enabled):
        with self.lock:
            if enabled and (self.mode != 'live' or not self.camera.is_running or
                            not self.tracker or not self.tracker._is_initialized or self.error or
                            time.monotonic() - getattr(self, '_last_live_frame', 0) > .5):
                raise ValueError('Start a working live camera and tracker before arming controls')
            self.controller.toggle_system_controls(enabled)
            if not enabled:
                self.controller.toggle_mouse_control(False)

    def mouse(self, enabled):
        with self.lock:
            if enabled and not self.config.system_controls_enabled:
                raise ValueError('Arm live controls before enabling the cursor')
            self.controller.toggle_mouse_control(enabled)
            self.controller.reset_tracking()

    def stop_camera(self):
        with self.lock:
            self.controller.emergency_stop()
            self._camera_requested = False
            self._reconfigure = True
            self.jpeg = b''

    def _run(self):
        import cv2
        frames, interval_start = 0, time.monotonic()
        try:
            while not self._stop.is_set():
                start = time.monotonic()
                with self.lock:
                    if self._reconfigure:
                        self.camera.stop()
                        if self.tracker:
                            self.tracker.close()
                        # Retain the manager if an old native camera read is still blocked.
                        if not (self.camera._thread and self.camera._thread.is_alive()):
                            self.camera = self._camera()
                        self.tracker = None
                        if self.mode == 'live' and self._camera_requested:
                            self.tracker = HandTracker(self.config.max_num_hands,
                                self.config.detection_confidence, self.config.tracking_confidence)
                            self.tracker.initialize()
                            ok = self.camera.start()
                            if not ok or not self.tracker._is_initialized:
                                self.error = self.camera.last_error or self.tracker.last_error
                        self._reconfigure = False
                    annotated = None
                    if self.mode == 'demo':
                        pose = self.demo_pose
                        if pose == 'auto':
                            pose = POSES[int((start-self.demo_started)/4) % len(POSES)]
                        annotated, points = render_demo(pose, draw_landmarks=self.config.show_landmarks)
                        result = self.controller.classifier.classify(points)
                        self.state.update(gesture=result.gesture.value, description=result.description,
                            action='Preview only', confidence=round(result.confidence*100), stability=0,
                            hand_count=1, tracking_status='Synthetic landmarks / no accuracy measurement')
                    elif self._camera_requested:
                        ok, frame = self.camera.read_frame()
                        if ok:
                            self._last_live_frame = start
                            tracked, annotated = self.tracker.process_frame(frame,
                                self.config.show_landmarks, self.config.mirror_preview)
                            if not self.tracker._is_initialized:
                                self.error = self.tracker.last_error
                            else:
                                self.error = ''
                            # Do not switch between two visible people/hands by list order.
                            if len(tracked.hands) == 1 and not self.camera.is_shutter_closed:
                                hand = tracked.hands[0]
                                if getattr(self, '_primary_hand', hand.handedness) != hand.handedness:
                                    self.controller.reset_tracking()
                                self._primary_hand = hand.handedness
                                result, ratio = self.controller.process_hand_data(hand.landmarks_norm, hand.handedness)
                            else:
                                result, ratio = self.controller.process_hand_data(None)
                            status = tracked.status_message
                            if tracked.hand_count > 1:
                                status = 'Multiple hands: commands suspended. Show one hand.'
                            if self.camera.is_shutter_closed:
                                status = 'Camera very dark or blocked. Check light and privacy shutter.'
                            self.state.update(gesture=result.gesture.value, description=result.description,
                                action=result.action_name, confidence=round(result.confidence*100),
                                stability=round(ratio*100), hand_count=tracked.hand_count, tracking_status=status)
                        else:
                            # Never execute commands on a repeated or stale frame.
                            if start - getattr(self, "_last_live_frame", start) > .25:
                                self.controller.process_hand_data(None)
                            if not self.camera.is_running or start - getattr(self, '_last_live_frame', start) > .5:
                                self.error = self.camera.last_error or 'Waiting for a fresh camera frame'
                                self.controller.emergency_stop() if self.config.system_controls_enabled else None
                                self.state.update(gesture='none', description='Camera unavailable', confidence=0,
                                                  stability=0, hand_count=0, fps=0)
                                self.jpeg = b''
                    else:
                        self.state.update(gesture='none', description='Camera stopped', confidence=0,
                                          stability=0,hand_count=0,tracking_status='Stopped',fps=0)
                    if annotated is not None:
                        frames += 1
                        elapsed = start - interval_start
                        if elapsed >= 1:
                            self.state['fps'] = round(frames/elapsed,1)
                            frames, interval_start = 0,start
                        self.state['latency_ms'] = round((time.monotonic()-start)*1000,1)
                        if self.config.show_fps:
                            cv2.putText(annotated, f"{self.state['fps']} FPS", (24,65), cv2.FONT_HERSHEY_SIMPLEX,.5,(180,180,180),1)
                        ok, buffer = cv2.imencode('.jpg',annotated,[cv2.IMWRITE_JPEG_QUALITY,85])
                        if ok:
                            self.jpeg = buffer.tobytes()
                self._stop.wait(max(.002,1/self.config.fps_limit-(time.monotonic()-start)))
        except Exception as exc:
            logger.exception('Vision worker failed')
            with self.lock:
                self.controller.emergency_stop()
                self.error = str(exc)
                self.jpeg = b''
        finally:
            self.camera.stop()
            if self.tracker:
                self.tracker.close()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)
        with self.lock:
            self.controller.emergency_stop()
