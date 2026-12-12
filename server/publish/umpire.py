"""Stage 8 publish: push each new verdict to the umpire screen (architecture §7 stage 8, §9, #35).

    python main.py umpire --serves data/serves --port 8000 [--cameras tcp://<pi>:5555 ...]
then open http://<server>:8000 on the umpire's screen.

With --cameras it also serves the live pictures (/cameras/<side>/live.mjpg), the guided lens
calibration (GET /calibration, POST /calibration/lens/<side>): see server/calib/live.py, and
each Pi's exposure mode (GET/POST /cameras/mode {"mode": "calibrate" | "game"}): see
server/ingest/control.py.

The pipeline already saves every serve as <serves>/<serve_id>/serve.json (store.py). This
watches that folder and pushes each new verdict to every open screen, so it needs no hook into
the pipeline and also works for serves re-run offline.

ponytail: Server-Sent Events, not a WebSocket. The push is one way (server to screen), SSE is
plain HTTP from the standard library, and the browser's EventSource reconnects by itself. Swap in
a WebSocket if the screen ever has to send something back.
ponytail: polls the folder every poll_s (0.25 s), well inside the 2 s done-when; inotify if not.
"""

import argparse
import json
import mimetypes
import pathlib
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from server.calib.live import Calibration
from server.ingest import control
from server.publish.store import SERVE_FILE

UI = pathlib.Path(__file__).resolve().parents[2] / "ui"  # the umpire screens, served as they are
HEARTBEAT_S = 15  # a comment line now and then, so a closed screen is noticed and dropped


class Verdicts:
    """Finds new serve.json files and hands each verdict to every waiting screen."""

    def __init__(self, serves: pathlib.Path):
        self.serves = pathlib.Path(serves)
        self.seen: dict[pathlib.Path, float] = {}
        self.messages: list[dict] = []  # every verdict published since start-up, in order
        self.changed = threading.Condition()
        self.scan(publish=False)  # serves already on disk are history, not news...
        if self.seen:  # ...but a screen opened now should still show the latest one
            latest = max(self.seen, key=self.seen.get)
            message = self.read(latest)
            if message:
                self.messages.append(message)

    def read(self, path: pathlib.Path) -> dict | None:
        try:
            serve = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):  # still being written: try again next poll
            return None
        return {
            "serve_id": serve["serve_id"],
            "folder": path.parent.name,
            "verdict": serve["verdict"],
            "saved_s": path.stat().st_mtime,
        }

    def scan(self, publish=True) -> int:
        """Publish verdicts from new or rewritten serve.json files. Returns how many."""
        found = 0
        for path in sorted(self.serves.glob(f"*/{SERVE_FILE}")):
            mtime = path.stat().st_mtime
            if self.seen.get(path) == mtime:
                continue
            message = self.read(path) if publish else None
            if publish and message is None:
                continue  # half-written; not marked seen, so the next scan retries it
            self.seen[path] = mtime
            if message:
                with self.changed:
                    self.messages.append(message)
                    self.changed.notify_all()
                found += 1
        return found

    def watch(self, poll_s: float):
        while True:
            time.sleep(poll_s)
            if self.serves.exists():
                self.scan()


LIVE = re.compile(r"/cameras/(left|right)/live\.mjpg")
LENS = re.compile(r"/calibration/lens/(left|right)")
LENS_ACTIONS = {"start", "calibrate", "reset"}


def make_handler(verdicts: Verdicts, calibration: Calibration):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/events":
                return self.events()
            if path == "/calibration":
                return self.send_json(calibration.snapshot())
            if path == "/status":
                return self.send_json(calibration.feeds.status())
            if match := LIVE.fullmatch(path):
                return self.live(match[1], with_lens_guide="lens" in self.path.partition("?")[2])
            if path == "/cameras/mode":
                return self.send_json({"cameras": control.ask_all(calibration.feeds.streams)})
            return self.ui_file()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return self.send_error(400, "send a JSON object")
            if path == "/cameras/mode":  # every Pi: calibrate (auto exposure) or game (pinned)
                if body.get("mode") not in control.MODES:
                    return self.send_error(400, f"mode must be one of {list(control.MODES)}")
                return self.send_json(
                    {"cameras": control.ask_all(calibration.feeds.streams, body["mode"])}
                )
            match = LENS.fullmatch(path)
            if not match:
                return self.send_error(404)
            action = body.get("action")
            if action not in LENS_ACTIONS:
                return self.send_error(400, f"action must be one of {sorted(LENS_ACTIONS)}")
            return self.send_json(calibration.act(match[1], action))

        def send_json(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def live(self, side, with_lens_guide=False):
            """MJPEG: the browser shows each JPEG part in place of the last, in a plain <img>.
            404 until that camera has sent a picture, so the screen says what it waits for."""
            if not calibration.feeds.has_picture(side):
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for jpeg in calibration.jpegs(side, with_lens_guide):
                    if jpeg is None:  # no picture for a while: an empty write finds a closed screen
                        self.wfile.write(b"\r\n")
                    else:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # screen closed or moved to another page

        def ui_file(self):
            name = self.path.split("?", 1)[0].lstrip("/") or "index.html"
            path = (UI / name).resolve()
            if not path.is_relative_to(UI) or not path.is_file():  # nothing outside ui/ is served
                return self.send_error(404)
            body = path.read_bytes()
            self.send_response(200)
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")  # screens pick up a new version on reload
            self.end_headers()
            self.wfile.write(body)
            return None

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with verdicts.changed:
                sent = max(0, len(verdicts.messages) - 1)  # start from the latest verdict
            try:
                while True:
                    with verdicts.changed:
                        verdicts.changed.wait_for(
                            lambda n=sent: len(verdicts.messages) > n, timeout=HEARTBEAT_S
                        )
                        new = verdicts.messages[sent:]
                    for message in new:
                        self.wfile.write(f"data: {json.dumps(message)}\n\n".encode())
                    if not new:
                        self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    sent += len(new)
            except (BrokenPipeError, ConnectionResetError):
                pass  # screen closed or reloaded

        def log_message(self, *args):
            pass  # one line per request would bury the verdicts

    return Handler


def serve(
    serves: pathlib.Path, port: int, poll_s: float = 0.25, calibration: Calibration | None = None
) -> ThreadingHTTPServer:
    """Start the umpire server in background threads; returns it (server_address has the port)."""
    verdicts = Verdicts(serves)
    threading.Thread(target=verdicts.watch, args=(poll_s,), daemon=True).start()
    calibration = calibration or Calibration()
    server = ThreadingHTTPServer(("", port), make_handler(verdicts, calibration))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    p = argparse.ArgumentParser(description="Stage 8: push each new verdict to the umpire screen")
    p.add_argument("--serves", type=pathlib.Path, default=pathlib.Path("data/serves"))
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--cameras",
        nargs="*",
        default=[],
        metavar="SOURCE",
        help="Pi streams (tcp://<pi>:5555) or recordings (<camera>.jsonl, looped)",
    )
    args = p.parse_args()
    server = serve(args.serves, args.port, calibration=Calibration(args.cameras))
    print(f"umpire screen on http://<this machine>:{server.server_address[1]}  (Ctrl-C to stop)")
    print(f"watching {args.serves}/*/{SERVE_FILE}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
