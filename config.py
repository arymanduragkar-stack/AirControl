"""Validated settings and atomic JSON persistence. No hardware imports."""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json
import math
import os
import tempfile

GESTURES = ('open_palm', 'peace_sign', 'thumbs_up', 'pointing', 'fist', 'pinch',
            'index_movement', 'two_finger_scroll', 'three_finger_toggle')

@dataclass
class AppConfig:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    fps_limit: int = 30
    mirror_preview: bool = True
    detection_confidence: float = .7
    tracking_confidence: float = .6
    max_num_hands: int = 2
    gesture_stability_duration: float = .35
    gesture_cooldown: float = 1.2
    click_cooldown: float = .4
    volume_cooldown: float = .2
    mouse_control_enabled: bool = False
    mouse_sensitivity: float = 1.5
    cursor_smoothing: float = .5
    mouse_deadzone: int = 4
    pinch_threshold: float = .055
    scroll_speed: int = 3
    system_controls_enabled: bool = False
    show_landmarks: bool = True
    show_fps: bool = True
    theme: str = 'dark'
    accent_color: str = '#06B6D4'
    enabled_gestures: dict = field(default_factory=lambda: dict.fromkeys(GESTURES, True))
    screenshots_dir: str = 'screenshots'
    logs_dir: str = 'logs'

    def to_dict(self):
        return asdict(self)

    def validate(self):
        # Strict types: JSON strings such as "false" must never enable controls.
        ranges = {
            'camera_index': (0, 20), 'camera_width': (160, 3840), 'camera_height': (120, 2160),
            'fps_limit': (1, 60), 'max_num_hands': (1, 2), 'detection_confidence': (.1, 1),
            'tracking_confidence': (.1, 1), 'gesture_stability_duration': (.1, 3),
            'gesture_cooldown': (.1, 10), 'click_cooldown': (.1, 5), 'volume_cooldown': (.1, 3),
            'mouse_sensitivity': (.2, 3), 'cursor_smoothing': (.05, .95),
            'mouse_deadzone': (0, 50), 'pinch_threshold': (.01, .12), 'scroll_speed': (1, 10),
        }
        default = AppConfig()
        for f in fields(self):
            value, expected = getattr(self, f.name), getattr(default, f.name)
            if f.name in ranges:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'{f.name} must be a finite number')
                if isinstance(expected, int) and not isinstance(value, int):
                    raise ValueError(f'{f.name} must be an integer')
                lo, hi = ranges[f.name]
                if not lo <= value <= hi:
                    raise ValueError(f'{f.name} must be between {lo} and {hi}')
            elif isinstance(expected, bool) and type(value) is not bool:
                raise ValueError(f'{f.name} must be true or false')
            elif isinstance(expected, str) and not isinstance(value, str):
                raise ValueError(f'{f.name} must be text')
        if self.theme not in ('dark', 'light', 'system'):
            raise ValueError('Invalid theme')
        import re
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', self.accent_color):
            raise ValueError('accent_color must be a hex color')
        for name in ('screenshots_dir', 'logs_dir'):
            path = Path(getattr(self, name))
            if not str(path) or path.is_absolute() or '..' in path.parts:
                raise ValueError(f'{name} must be a relative project directory')
        if not isinstance(self.enabled_gestures, dict) or set(self.enabled_gestures) - set(GESTURES):
            raise ValueError('Invalid enabled_gestures')
        if any(type(v) is not bool for v in self.enabled_gestures.values()):
            raise ValueError('Gesture switches must be true or false')
        self.enabled_gestures = {**default.enabled_gestures, **self.enabled_gestures}
        return self

    def updated(self, patch):
        if not isinstance(patch, dict):
            raise ValueError('Settings must be an object')
        unknown = set(patch) - set(self.to_dict())
        if unknown:
            raise ValueError('Unknown settings: ' + ', '.join(sorted(unknown)))
        data = self.to_dict()
        if 'enabled_gestures' in patch and isinstance(patch['enabled_gestures'], dict):
            patch = {**patch, 'enabled_gestures': {**data['enabled_gestures'], **patch['enabled_gestures']}}
        return AppConfig(**{**data, **patch}).validate()


def load_config(root):
    path = Path(root) / 'config.json'
    if not path.exists():
        return AppConfig()
    try:
        config = AppConfig().updated(json.loads(path.read_text(encoding='utf-8')))
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid {path.name}: {exc}. Correct it or restore config.example.json.') from exc
    # An application restart always requires explicit arming.
    config.system_controls_enabled = config.mouse_control_enabled = False
    return config


def save_config(config, root):
    config.validate()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data = config.to_dict()
    data['system_controls_enabled'] = data['mouse_control_enabled'] = False
    fd, name = tempfile.mkstemp(prefix='config-', suffix='.tmp', dir=root)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, root / 'config.json')
    finally:
        if os.path.exists(name):
            os.unlink(name)
