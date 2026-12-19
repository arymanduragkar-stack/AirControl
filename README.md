# AirControl 2.0

A local gesture-controlled computer interface with a browser dashboard, webcam hand tracking, and a hardware-free simulation. The supplied archive was incomplete; this version restores a runnable application and replaces the unavailable desktop UI with one maintained browser interface.

## Quick start — Windows 10 / 11

Use Python **3.10–3.12, 64-bit**. Extract the ZIP first and open a terminal in the `AirControl` folder, where `main.py` is located.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

The local dashboard opens at **http://127.0.0.1:5000**. The default simulation requires no webcam, display automation permissions, or MediaPipe initialization. It renders synthetic landmarks; it never executes computer actions.

If Python 3.12 is not installed, install it or replace `py -3.12` with an installed supported Python version. `start_windows.bat` runs an existing virtual environment; `setup_windows.bat` creates it and installs packages.

## Live camera

1. Open the dashboard and select **Live camera**, or launch `python main.py --live`.
2. Permit Python to access your webcam. Close other camera apps; open any physical privacy shutter. Change the camera index in Tracking preferences if necessary.
3. Confirm that the preview shows your hand and tracks landmarks. Show **one hand** when using controls. When more than one hand is detected, commands pause.
4. Enable **Master controls**. Enable **Cursor mode** separately for cursor movement and pinch clicks.
5. Hold a pose until the stability bar fills. Release a discrete pose before repeating it.
6. Press **Esc while the dashboard has focus**, or click **Emergency stop**, to disable controls. Ctrl+C in the server terminal exits the app. Esc is not a global keyboard hook and cannot work from another application.

Mode switches, camera stop, hardware settings changes, camera failure, and application restart disarm controls. Closing every browser tab does not itself stop the server; stop it from the terminal when finished. Hiding a dashboard tab sends a best-effort stop request, but this is not a substitute for stopping the process.

The official MediaPipe task model is included at `assets/hand_landmarker.task`. If removed or damaged, restore it using:

```bash
python main.py --setup-model
```

This is an explicit network download. Normal launch does not download models. The model and Python packages are third-party components with their own licenses. Model source and SHA-256 are recorded in `assets/MODEL_INFO.md`.

## Gesture mapping

| Pose | Action | Behavior |
| --- | --- | --- |
| Open palm | Media play/pause | Once per stable hold |
| Spread index + middle (V) | Desktop screenshot | Once per stable hold |
| Thumbs up | Volume up | Repeats at configured rate |
| Index pointing, cursor off | Volume down | Repeats at configured rate |
| Index pointing, cursor on | Cursor movement | Stable continuous tracking |
| Thumb + index pinch | Left click | Once per hold; cursor mode required |
| Two parallel fingers | Scroll | Move vertically after holding steady |
| Index + middle + ring | Toggle cursor mode | Once per stable hold |
| Fist | Neutral standby | Resets movement anchors |

All computer actions require live mode and Master controls. Simulation always stays dry even if a configuration object is changed elsewhere. Per-gesture checkboxes disable actions; the preview can still classify and display a disabled pose. Cursor movement has its own `index_movement` setting in `config.json`; the Pointing checkbox controls the volume-down gesture.

## Preferences

The dashboard saves validated JSON settings atomically. Camera settings recreate the camera/tracker and disarm actions. Other settings apply during processing. `config.example.json` provides defaults. JSON booleans must be `true` or `false`, not quoted strings. Invalid configuration produces a clear startup error and is not silently overwritten. Arming flags are never restored from disk.

Cursor sensitivity scales motion around the interaction region's center. Higher smoothing values respond faster; lower values smooth more. Scroll speed is in wheel steps, rather than the previous platform-dependent multiplier. Start with the default three steps and reduce if needed.

## Commands

```bash
python main.py --demo
python main.py --live
python main.py --no-browser --port 5050
python main.py --diagnose
python main.py --setup-model
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`--diagnose` checks package availability and configuration without opening hardware. It cannot verify OS permissions, native shared libraries, or webcam operation. Run tests from the extracted project folder.

## Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

On Debian/Ubuntu, MediaPipe may need `libgles2` and OpenCV may need `libgl1` / `libglib2.0-0`; these are system packages, not pip packages. Missing native-library errors appear in the live status. macOS needs Camera, Accessibility, and Screen Recording permissions for the corresponding features. PyAutoGUI support on Wayland is limited; use an appropriate supported desktop session. Windows is the primary automation target; media keys and screenshot behavior vary by OS/application.

Only install **one OpenCV wheel family** in the virtual environment. This project uses `opencv-contrib-python` because MediaPipe also depends on it. Do not additionally install `opencv-python` or `opencv-python-headless` into that environment.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Cannot open camera | Grant permission, close other apps, check camera index; use Start camera to retry |
| Preview very dark | Improve lighting; check privacy shutter; the black-image heuristic cannot distinguish these causes |
| Missing tracker/model | Install requirements; restore model with `--setup-model`; read the exact dashboard error |
| Camera unplugged | Controls disarm after feed loss; reconnect and restart camera |
| Port already in use | Pass `--port 5050` |
| Controls do not act | Verify live mode, tracker readiness, Master controls, enabled gesture, and hold stability |
| Pinch does nothing | Enable cursor mode, straighten the index toward the thumb, and release between clicks |
| Invalid config | Correct the reported value or copy `config.example.json` over `config.json` |
| Flask bind/start error | Check port availability; terminal errors are authoritative |

Camera APIs can block inside operating-system drivers. The camera manager refuses to overlap a new capture worker with an old blocked one; reconnect or restart the process if the driver does not return. A local web dashboard is not a hard real-time safety controller.

## Structure

- `main.py`: launcher, diagnostics, optional model setup.
- `config.py` / `config.json`: strict settings validation and persistence.
- `camera.py`: threaded capture, fresh-frame delivery, error reporting.
- `hand_tracking.py`: MediaPipe Tasks plus legacy Solutions adapter and visual overlays.
- `gesture_recognition.py`: 21-landmark geometric classification, without ML training.
- `gesture_controller.py`: stability, cooldowns, one-shot actions, interlocks.
- `system_controls.py`: Windows native controls and PyAutoGUI/Pillow fallbacks.
- `runtime.py`: single processing owner, lifecycle, dry simulation, synchronization.
- `web_app.py`, `templates/`, `static/`: local Flask API and responsive dashboard.
- `simulation.py`: deterministic geometric fixtures for demo/tests.
- `tests/`: automated regression tests without real OS actions.
- `docs/`: current repair notes, verification, original documents for reference.

The application binds to loopback, validates Host headers, and requires a per-run request token for mutations. It is intended to run locally, not on a public server. The camera is the camera attached to the **computer running Python**, not a phone visiting a remote page. Screenshots capture that computer's desktop and remain under `screenshots/`; logs remain under `logs/`.

## Validation and limits

See `docs/VALIDATION.md` for the exact checks and environment limitations. Synthetic tests prove expected rule and control behavior; they do not establish real-world gesture accuracy. The supplied `test_frame.jpeg` is a near-black frame, not a hand-recognition test dataset. No recognition accuracy percentage, universal camera-angle invariance, or measured hardware FPS is claimed. Difficult lighting, occlusion, motion blur, and similar poses can confuse the geometric classifier.
