"""Local browser dashboard. Importing this module opens no devices or server."""
import secrets
import time
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, request
from runtime import Runtime


def create_app(runtime=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
    service = runtime or Runtime(Path(__file__).resolve().parent)
    app.extensions['aircontrol'] = service
    token = secrets.token_urlsafe(32)

    @app.before_request
    def local_only():
        # Restrict Host as well as bind address to resist DNS rebinding.
        if request.host.split(':')[0] not in ('localhost','127.0.0.1'):
            return jsonify(error='Use http://127.0.0.1:5000 on this computer'), 403
        if request.method == 'POST' and not secrets.compare_digest(request.headers.get('X-AirControl-Token',''), token):
            return jsonify(error='Refresh the local dashboard before changing controls'), 403

    @app.after_request
    def response_headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.errorhandler(ValueError)
    def invalid(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(OSError)
    def storage_error(exc):
        app.logger.exception('Local device or storage error')
        return jsonify(error='Device or storage operation failed; check the terminal log'), 500

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data,dict):
            raise ValueError('Expected a JSON object')
        return data

    def boolean(data, key):
        value = data.get(key)
        if type(value) is not bool:
            raise ValueError(key + ' must be true or false')
        return value

    @app.get('/')
    def index():
        return render_template('index.html', token=token)

    @app.get('/api/state')
    def state():
        return jsonify(service.snapshot())

    @app.get('/api/history')
    def history():
        return jsonify(service.history())

    @app.get('/api/settings')
    def settings():
        with service.lock:
            return jsonify(service.config.to_dict())

    @app.post('/api/settings')
    def update_settings():
        return jsonify(settings=service.settings(body()),status='saved')

    @app.post('/api/mode')
    def mode():
        data = body()
        service.start(data.get('mode'))
        return jsonify(service.snapshot())

    @app.post('/api/demo')
    def demo():
        from simulation import POSES
        data = body()
        if data.get('pose') not in ('auto', *POSES):
            raise ValueError('Unknown demo pose')
        with service.lock:
            service.demo_pose = data['pose']
            service.demo_started = time.monotonic()
        return jsonify(service.snapshot())

    @app.post('/api/controls')
    def controls():
        service.arm(boolean(body(),'enabled'))
        return jsonify(service.snapshot())

    @app.post('/api/mouse')
    def mouse():
        service.mouse(boolean(body(),'enabled'))
        return jsonify(service.snapshot())

    @app.post('/api/emergency_stop')
    def emergency_stop():
        with service.lock:
            service.controller.emergency_stop()
        return jsonify(service.snapshot())

    @app.post('/api/camera')
    def camera():
        enabled = boolean(body(),'enabled')
        if enabled:
            service.start('live')
        else:
            service.stop_camera()
        return jsonify(service.snapshot())

    @app.post('/api/screenshot')
    def screenshot():
        with service.lock:
            if service.mode != 'live' or not service.config.system_controls_enabled:
                raise ValueError('Screenshots require armed live controls')
            path = service.controller.system.capture_screenshot()
            if not path:
                return jsonify(error='Screenshot unavailable or cooldown active'), 409
            service.controller._record_action('MANUAL_SNAP','Captured Screenshot',True,Path(path).name)
            return jsonify(status='saved', filename=Path(path).name)

    @app.get('/video_feed')
    def video():
        def frames():
            previous = None
            while not service._stop.is_set():
                with service.lock:
                    jpeg = service.jpeg
                if jpeg and jpeg is not previous:
                    previous = jpeg
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n'
                time.sleep(.02)
        return Response(frames(),mimetype='multipart/x-mixed-replace; boundary=frame')
    return app

if __name__ == '__main__':
    from main import main
    main()
