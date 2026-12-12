"""python main.py render-ball: turn the 3D ball model once into data/ball_frames/ for the video.

Opens a page in the browser that renders ball_model/ball.glb with three.js, one degree a frame,
and posts each frame back here to be saved. Needs a browser with WebGL and internet for three.js.
"""

import re
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tools.replay.ball_sprites import BALL_FRAMES_DIR

PAGE_DIR = Path(__file__).parent / "ball_model"
PORT = 8766
FRAME_NAME = re.compile(r"\d{3}\.png")


def frame_saver(output: Path, finished: threading.Event) -> type[SimpleHTTPRequestHandler]:
    """Return a handler that serves the page, saves posted frames and notes when it is done."""

    class FrameSaver(SimpleHTTPRequestHandler):
        def __init__(self, *arguments, **keywords):
            super().__init__(*arguments, directory=str(PAGE_DIR), **keywords)

        def do_POST(self) -> None:  # noqa: N802 (the name http.server calls)
            name = Path(self.path).name
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if name == "done":
                finished.set()
            elif FRAME_NAME.fullmatch(name):
                (output / name).write_bytes(body)
            else:
                self.send_error(404)
                return
            self.send_response(204)
            self.end_headers()

        def log_message(self, *arguments) -> None:
            pass

    return FrameSaver


def main() -> None:
    BALL_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    finished = threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), frame_saver(BALL_FRAMES_DIR, finished))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    webbrowser.open(f"http://127.0.0.1:{PORT}/index.html")
    print("rendering the ball in your browser...")
    finished.wait()
    server.shutdown()
    print(f"saved {len(list(BALL_FRAMES_DIR.glob('*.png')))} frames to {BALL_FRAMES_DIR}")
