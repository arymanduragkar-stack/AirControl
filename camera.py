"""Single-owner capture worker; delivers only fresh frames and surfaces failures."""
import logging
import sys
import threading
import time

logger = logging.getLogger(__name__)

class CameraManager:
    def __init__(self, camera_index=0, width=640, height=480, target_fps=30):
        self.camera_index, self.width, self.height, self.target_fps = camera_index, width, height, target_fps
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self._cap = None
        self._running = False
        self._latest_frame = None
        self._sequence = self._consumed = 0
        self._last_frame_at = 0
        self._last_error = ''
        self.measured_fps = 0.
        self.is_shutter_closed = False

    @staticmethod
    def _open(index):
        import cv2
        return cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(index)

    @staticmethod
    def find_available_cameras(max_tested=4):
        available = []
        for index in range(max_tested):
            cap = CameraManager._open(index)
            try:
                if cap.isOpened() and cap.read()[0]:
                    available.append(index)
            finally:
                cap.release()
        return available

    def start(self):
        if self._running:
            return True
        if self._thread and self._thread.is_alive():
            self._last_error = 'Previous camera read is still stopping; reconnect camera and retry.'
            return False
        import cv2
        cap = self._open(self.camera_index)
        if not cap.isOpened():
            cap.release()
            self._last_error = f'Cannot open camera {self.camera_index}. Check permissions and other camera apps.'
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self._cap = cap
        self._last_error = ''
        self._stop.clear()
        self._running = True
        self._thread = threading.Thread(target=self._capture_worker, args=(cap,), daemon=True, name='Camera')
        self._thread.start()
        return True

    def _capture_worker(self, cap):
        count, dark, failures = 0, 0, 0
        started = time.monotonic()
        try:
            while not self._stop.is_set():
                tick = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    with self._lock:
                        self._latest_frame = None
                        self._last_error = 'Camera feed interrupted. Stop and restart the camera.'
                    if failures >= 10:
                        break
                    self._stop.wait(.05)
                    continue
                failures = 0
                dark = dark + 1 if frame.mean() < 3 else 0
                with self._lock:
                    self._latest_frame = frame
                    self._sequence += 1
                    self._last_frame_at = time.monotonic()
                    self.is_shutter_closed = dark >= 6
                    self._last_error = ''
                count += 1
                elapsed = time.monotonic() - started
                if elapsed >= 1:
                    self.measured_fps = round(count / elapsed, 1)
                    count, started = 0, time.monotonic()
                self._stop.wait(max(0, 1 / self.target_fps - (time.monotonic() - tick)))
        except Exception as exc:
            self._last_error = f'Camera read failed: {exc}'
            logger.exception('Camera worker failed')
        finally:
            cap.release()
            self._running = False
            with self._lock:
                self._latest_frame = None

    def read_frame(self):
        with self._lock:
            if (not self._running or self._latest_frame is None or self._sequence == self._consumed
                    or time.monotonic() - self._last_frame_at > .5):
                return False, None
            self._consumed = self._sequence
            return True, self._latest_frame.copy()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._running = False
        with self._lock:
            self._latest_frame = None
            self.measured_fps = 0.
            self.is_shutter_closed = False

    def change_camera(self, new_index):
        running = self.is_running
        self.stop()
        self.camera_index = new_index
        return self.start() if running else True

    @property
    def is_running(self):
        return self._running

    @property
    def last_error(self):
        return self._last_error
