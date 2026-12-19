"""AirControl launcher. python main.py --help"""
import argparse
import importlib.util
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def setup_model():
    """Explicit, bounded download from the official MediaPipe distribution."""
    import os
    import urllib.request
    import zipfile
    from hand_tracking import MODEL_URL
    directory = ROOT / 'assets'
    directory.mkdir(exist_ok=True)
    target, temporary = directory / 'hand_landmarker.task', directory / 'hand_landmarker.task.part'
    try:
        with urllib.request.urlopen(MODEL_URL,timeout=30) as response, temporary.open('wb') as stream:
            total = 0
            while chunk := response.read(65536):
                total += len(chunk)
                if total > 32 * 1024 * 1024:
                    raise ValueError('Unexpected model size')
                stream.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise ValueError('Downloaded file is not a valid MediaPipe task archive')
        os.replace(temporary,target)
        print('Model saved:',target)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='AirControl local touchless computer controller')
    parser.add_argument('--live',action='store_true',help='Start a local webcam instead of the default simulation')
    parser.add_argument('--demo',action='store_true',help='Start simulation (default; never emits computer actions)')
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--port',type=int,default=5000)
    parser.add_argument('--diagnose',action='store_true',help='Check configuration and dependencies without opening hardware')
    parser.add_argument('--setup-model',action='store_true',help='Download the official hand-landmarker model')
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error('port must be between 1024 and 65535')
    if args.live and args.demo:
        parser.error('choose either --live or --demo')
    if args.setup_model:
        try:
            setup_model()
            return 0
        except Exception as exc:
            print('Model setup failed:',exc,file=sys.stderr)
            return 1
    from config import load_config
    try:
        config = load_config(ROOT)
    except ValueError as exc:
        print(exc,file=sys.stderr)
        return 1
    if args.diagnose:
        missing = []
        for module in ('flask','cv2','numpy','mediapipe','pyautogui','PIL'):
            exists = importlib.util.find_spec(module) is not None
            print(f'{module}: {"installed" if exists else "missing"}')
            if not exists and module in ('flask','cv2','numpy'):
                missing.append(module)
        print('Configuration: valid; computer controls start disabled')
        print('MediaPipe task model:', 'present' if (ROOT/'assets/hand_landmarker.task').exists() else 'missing; run --setup-model for Tasks live tracking')
        print('Camera and OS control permissions require a live test on your computer.')
        return int(bool(missing))
    logs = ROOT/config.logs_dir
    logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(logs/'aircontrol.log',encoding='utf-8')])
    try:
        from web_app import create_app
        app = create_app()
    except ImportError as exc:
        print(f'Missing dependency: {exc}. Run python -m pip install -r requirements.txt',file=sys.stderr)
        return 1
    service = app.extensions['aircontrol']
    service.start('live' if args.live else 'demo')
    url = f'http://127.0.0.1:{args.port}'
    print('AirControl dashboard:',url)
    if not args.no_browser:
        import threading
        import webbrowser
        timer = threading.Timer(1,lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        app.run(host='127.0.0.1',port=args.port,debug=False,threaded=True,use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        service.close()
    return 0

if __name__ == '__main__':
    sys.exit(main())
