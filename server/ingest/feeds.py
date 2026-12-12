"""Live camera pictures on the server: the newest decoded frame from each Pi, each camera's link,
frame rate, exposure and ping, and one JPEG of the picture that every screen watching shares."""

import collections
import pathlib
import threading
import time

import cv2

from server.ingest import control
from server.ingest.ingest import frames_from, ingest, live
from server.ingest.receiver import subscribe
from server.ingest.recording import SessionRecorder

SIDES = ("left", "right")
FPS_WINDOW = 46  # frames behind the measured frame rate: about the last second
CONNECTED_S = 2.0  # a camera silent for longer than this counts as disconnected
STREAM_FPS = 10  # the screens only need to follow the action, not every frame
STREAM_WIDTH = 960
JPEG_QUALITY = 80
RECENT_FRAMES = 3  # the most frames in a row a live detector looks at once (WASB takes 3)
PING_EVERY_S = 2.0  # as often as the screens ask for /status


def small(image):
    """The picture scaled to STREAM_WIDTH wide, for the screens."""
    scale = STREAM_WIDTH / image.shape[1]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def to_jpeg(image):
    """The picture as JPEG bytes."""
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def looped(jsonl):
    """A recording played back at its own frame rate, forever: try the screens without a Pi."""
    while True:
        for frame in frames_from(pathlib.Path(jsonl)):
            time.sleep(frame.header.frame_duration_us / 1e6)
            yield frame


class CameraFeeds:
    """The newest frame from every camera source, each read on its own thread, so decoding one
    stream never holds up the other."""

    def __init__(self, sources=()):
        self.streams = [source for source in sources if "://" in source]  # live Pis, not files
        self.latest = {}  # side -> (Frame, monotonic s it arrived)
        self.recent_ns = {side: collections.deque(maxlen=FPS_WINDOW) for side in SIDES}
        self.recent_frames = {side: collections.deque(maxlen=RECENT_FRAMES) for side in SIDES}
        self.new_frame = threading.Condition()
        self.shared_jpeg = {}  # side -> (Frame, its JPEG, monotonic s it was made)
        self.shared_lock = threading.Lock()
        self.ping_ms = {}  # side -> round trip to its Pi; None while the Pi does not answer
        self.recorder: SessionRecorder | None = None  # set while a serve is being recorded
        self.recorder_lock = threading.Lock()  # both cameras' threads write to one session
        for source in sources:
            threading.Thread(target=self.receive, args=(source,), daemon=True).start()
        for stream in self.streams:
            threading.Thread(target=self.ping, args=(stream,), daemon=True).start()

    def receive(self, source: str):
        """Keep the newest decoded frame of the camera behind `source`, forever."""
        frames = (
            ingest(self.recorded(live(subscribe([source])))) if "://" in source else looped(source)
        )
        for frame in frames:
            self.put(frame)

    def recorded(self, messages):
        """Pass each raw message on, writing it to the session being recorded, if any."""
        for message in messages:
            with self.recorder_lock:
                if self.recorder is not None:
                    self.recorder.write(message)
            yield message

    def start_recording(self, folder: pathlib.Path):
        """Record both cameras' raw video into folder until stop_recording."""
        with self.recorder_lock:
            self.recorder = SessionRecorder(folder)

    def stop_recording(self):
        """Close the session being recorded, so it can be replayed."""
        with self.recorder_lock:
            recorder, self.recorder = self.recorder, None
        if recorder is not None:
            recorder.close({"recorded_live": True})

    def ping(self, stream: str):
        """Time a mode question to the Pi behind `stream` every PING_EVERY_S, forever."""
        side = None  # known from the Pi's first answer
        while True:
            started = time.monotonic()
            reply = control.ask(stream, timeout_s=PING_EVERY_S)
            round_trip_ms = round((time.monotonic() - started) * 1000)
            answered = "camera_id" in reply
            if answered:
                side = str(reply["camera_id"]).removeprefix("side_")
            if side:
                self.ping_ms[side] = round_trip_ms if answered else None
            time.sleep(max(0.0, PING_EVERY_S - (time.monotonic() - started)))

    def put(self, frame):
        """Make `frame` its camera's newest and wake everything waiting for one."""
        side = str(frame.header.camera_id).removeprefix("side_")
        with self.new_frame:
            self.latest[side] = (frame, time.monotonic())
            self.recent_ns[side].append(frame.header.sensor_timestamp_ns)
            self.recent_frames[side].append(frame)
            self.new_frame.notify_all()

    def next_frame(self, side, last, timeout):
        """The newest frame of `side` that is not `last`, or None after `timeout`."""
        with self.new_frame:
            self.new_frame.wait_for(
                lambda: side in self.latest and self.latest[side][0] is not last, timeout
            )
            frame = self.latest.get(side, (None,))[0]
        return None if frame is last else frame

    def latest_frames(self, side, count):
        """The camera's last `count` frames in a row (up to RECENT_FRAMES), oldest first."""
        with self.new_frame:
            return list(self.recent_frames[side])[-count:]

    def has_picture(self, side):
        """True once the camera has sent at least one frame."""
        with self.new_frame:
            return side in self.latest

    def connected(self, side):
        """True while the camera keeps sending frames."""
        with self.new_frame:
            return side in self.latest and time.monotonic() - self.latest[side][1] < CONNECTED_S

    def frame_rate(self, side):
        """Frames per second over the last FPS_WINDOW frames, from sensor times; None before two."""
        with self.new_frame:
            times_ns = list(self.recent_ns[side])
        if len(times_ns) < 2:
            return None
        return (len(times_ns) - 1) * 1e9 / (times_ns[-1] - times_ns[0])

    def status(self):
        """GET /status: each camera's link, measured frame rate and exposure, from frame headers,
        and its ping (the round trip of a question to its Pi).
        cameras_apart_ms and serve_area_in_view stay None until sync and court poses run live."""
        cameras = {}
        for side in SIDES:
            with self.new_frame:
                latest = self.latest.get(side)
            fps = self.frame_rate(side)
            cameras[side] = {
                "connected": self.connected(side),
                "fps": round(fps, 1) if fps else None,
                "exposure_ms": round(latest[0].header.exposure_us / 1000, 2) if latest else None,
                "ping_ms": self.ping_ms.get(side),
            }
        return {"cameras": cameras, "cameras_apart_ms": None, "serve_area_in_view": None}

    def shared(self, side, frame):
        """(frame, JPEG) every screen shows now: made at most STREAM_FPS times a second however
        many screens watch; the first to ask after that makes the next from `frame`."""
        with self.shared_lock:
            made = self.shared_jpeg.get(side)
            if made is None or time.monotonic() - made[2] >= 1 / STREAM_FPS:
                made = (frame, to_jpeg(small(frame.image)), time.monotonic())
                self.shared_jpeg[side] = made
            return made[0], made[1]

    def jpegs(self, side, draw=None, timeout=15.0):
        """JPEGs of the live picture at up to STREAM_FPS. With `draw` (image -> image) this screen
        gets a picture of its own, such as the lens overlay; without it, the shared one.
        Yields None when the camera is silent for `timeout`, so the caller can check its screen."""
        last = None
        while True:
            started = time.monotonic()
            frame = self.next_frame(side, last, timeout)
            if frame is None:
                yield None
                continue
            if draw is None:
                last, jpeg = self.shared(side, frame)
            else:
                last, jpeg = frame, to_jpeg(draw(frame.image))
            yield jpeg
            time.sleep(max(0.0, 1 / STREAM_FPS - (time.monotonic() - started)))  # the rest of it
