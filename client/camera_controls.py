import json
import pathlib

import yaml

MODES = ("game", "calibrate")


FLICKER_MANUAL = 1  # libcamera AeFlickerModeEnum: 0 off, 1 manual, 2 auto


ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "config" / "node.yaml", camera_id=None):
    """The node settings; with camera_id, that camera's own controls replace the shared ones."""
    config = yaml.safe_load(pathlib.Path(path).read_text())
    if camera_id is not None:
        config["controls"] |= config["cameras"][camera_id]
    return config


def frame_duration_us(fps):
    return round(1_000_000 / fps)


def camera_controls(cfg):
    """libcamera controls that pin every automatic setting, so frames stay consistent."""
    pinned = cfg["controls"]
    duration = frame_duration_us(cfg["sensor"]["fps"])
    return {
        "AeEnable": False,
        "AwbEnable": False,
        "ExposureTime": pinned["exposure_us"],
        "AnalogueGain": pinned["analogue_gain"],
        "ColourGains": tuple(pinned["colour_gains"]),
        "FrameDurationLimits": (duration, duration),
    }


def mode_controls(cfg, mode):
    """Controls for an exposure mode.

    game: every automatic setting pinned (camera_controls): short exposure, constant ball colour.
    calibrate: auto exposure and white balance, so a board held still is bright and sharp
    whatever the room. Exposure is kept to whole periods of the lights' flicker (no dark bands)
    and the frame rate stays fixed, which also caps exposure at one frame (~21 ms).
    """
    if mode == "game":
        return camera_controls(cfg)
    if mode != "calibrate":
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    duration = frame_duration_us(cfg["sensor"]["fps"])
    return {
        "AeEnable": True,
        "AwbEnable": True,
        "AeFlickerMode": FLICKER_MANUAL,
        "AeFlickerPeriod": cfg["calibrate"]["flicker_period_us"],
        "FrameDurationLimits": (duration, duration),
    }


def supported(controls, available):
    """Only the controls this camera has: AeFlicker* is missing from older libcamera builds."""
    return {name: value for name, value in controls.items() if name in available}


class ModeControl:
    """Takes the server's mode requests on a ZeroMQ REP socket and applies them live.

    Request {"mode": "game" | "calibrate"} switches; {} only asks. The reply is always
    {"camera_id", "mode"}, or {"error"} for a request it could not apply.
    ponytail: REP answers one request at a time; plenty for a button press now and then.
    """

    def __init__(self, camera, cfg, camera_id, mode, available):
        self.camera, self.cfg, self.camera_id = camera, cfg, camera_id
        self.mode, self.available = mode, available

    def handle(self, request: dict) -> dict:
        mode = request.get("mode")
        if mode is not None:
            try:
                controls = supported(mode_controls(self.cfg, mode), self.available)
            except ValueError as error:
                return {"camera_id": self.camera_id, "mode": self.mode, "error": str(error)}
            self.camera.set_controls(controls)
            self.mode = mode
            print(f"exposure mode: {mode}")
        return {"camera_id": self.camera_id, "mode": self.mode}

    def serve(self, socket, stop):
        """Answer requests on a bound REP socket until stop is set (runs on its own thread).

        This thread owns the socket and closes it: a ZeroMQ socket closed from another thread
        while recv() waits on it can abort the whole process.
        """
        while not stop.is_set():
            if not socket.poll(100):
                continue
            raw = socket.recv()
            try:
                request = json.loads(raw)
                reply = self.handle(request if isinstance(request, dict) else {})
            except Exception as error:  # a bad request must never take the camera down
                reply = {"camera_id": self.camera_id, "mode": self.mode, "error": str(error)}
            socket.send_json(reply)
        socket.close(linger=0)
