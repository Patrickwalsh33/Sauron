"""Camera node capture: fixed controls, hardware H.264, per-frame sensor metadata (§4, issue #4).

Runs on the Pi. Picamera2 comes from apt (python3-picamera2), so create the venv with
`python3 -m venv --system-site-packages .venv`.

    python -m client.capture --auto                              # print AE/AWB values for config
    python -m client.capture --camera-id side_left --check 60    # record 60 s, report frame timing
    python -m client.capture --camera-id side_left               # record until Ctrl-C
    python -m client.capture --camera-id side_left --publish tcp://*:5555   # also stream (§5)
    python -m client.capture --camera-id side_left --publish tcp://*:5555 --control tcp://*:5556

--control lets the server switch the exposure mode while the camera runs (ModeControl):
game pins every setting (camera_controls); calibrate turns auto exposure on, for a bright
picture of a board held still. --mode picks the mode at start (default game).

Each run writes to data/raw/: <camera_id>_<start>.h264, a .jsonl with one metadata line per frame,
and a .session.json with the config used and a sample of the Pi's clocks (for stage 2 sync).
"""

import argparse
import collections
import json
import math
import pathlib
import queue
import signal
import statistics
import sys
import threading
import time
from itertools import pairwise

import yaml

from lib.contracts import CameraId, FrameHeader
from lib.transport import pack

try:
    from picamera2.outputs import Output
except ImportError:  # not on a Pi: the pure functions below still import and test
    Output = object

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAMERA_IDS = ("side_left", "side_right")
MODES = ("game", "calibrate")
FLICKER_MANUAL = 1  # libcamera AeFlickerModeEnum: 0 off, 1 manual, 2 auto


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


def frame_stats(sensor_ts_ns, encoder_ts_us, durations_us, gap_factor):
    """Timing report from the sensor timestamps; the encoder ones check frame/metadata pairing.

    Compared against the frame duration the sensor reports, not the nominal fps: the OV5647
    sets timing in line-length steps, so 46 fps comes out as ~21712 us (46.057 fps).
    """
    intervals_us = [(b - a) / 1000 for a, b in pairwise(sensor_ts_ns)]
    span_s = (sensor_ts_ns[-1] - sensor_ts_ns[0]) / 1e9
    skew_us = max(
        abs((s - sensor_ts_ns[0]) / 1000 - (e - encoder_ts_us[0]))
        for s, e in zip(sensor_ts_ns, encoder_ts_us, strict=True)
    )
    reported_us = statistics.fmean(durations_us)
    return {
        "frames": len(sensor_ts_ns),
        "fps": (len(sensor_ts_ns) - 1) / span_s,
        "reported_fps": 1_000_000 / reported_us,
        "mean_interval_us": statistics.fmean(intervals_us),
        "jitter_us": statistics.pstdev(intervals_us),
        "max_interval_us": max(intervals_us),
        "gaps": sum(i > gap_factor * reported_us for i in intervals_us),
        "encoder_skew_us": skew_us,
    }


def check_failures(stats, cfg, unmatched=0, leftover=0):
    """Issue #4 'done when': 46 fps with no drift or drops. Returns the failed checks."""
    c = cfg["check"]
    failures = []
    if abs(stats["fps"] - stats["reported_fps"]) > c["max_fps_error"]:
        failures.append(
            f"measured fps {stats['fps']:.3f}, sensor reports {stats['reported_fps']:.3f}"
        )
    if abs(stats["reported_fps"] - cfg["sensor"]["fps"]) > c["max_mode_error"]:
        failures.append(
            f"sensor runs at {stats['reported_fps']:.3f} fps, config asks for "
            f"{cfg['sensor']['fps']}: wrong sensor mode"
        )
    if stats["jitter_us"] > c["max_jitter_us"]:
        failures.append(f"jitter {stats['jitter_us']:.0f} us > {c['max_jitter_us']}")
    if stats["gaps"]:
        failures.append(f"{stats['gaps']} dropped frame(s)")
    if stats["encoder_skew_us"] > c["max_encoder_skew_us"]:
        failures.append(f"encoder/sensor skew {stats['encoder_skew_us']:.0f} us: pairing is off")
    if unmatched:
        failures.append(f"{unmatched} encoded frame(s) had no metadata")
    # ponytail: the last capture can miss the encoder at stop_recording(), so a tail of
    # max_leftover is allowed. Ceiling: this can't tell that apart from the encoder skipping the
    # very first frame (also skew 0, leftover 1). Pair by timestamp if that ever shows up.
    if leftover > c["max_leftover"]:
        failures.append(f"{leftover} captured frame(s) never encoded: pairing is off")
    return failures


class FrameRecorder(Output):
    """Picamera2 output: writes H.264 and pairs each encoded frame with its request metadata.

    ponytail: pairs by order (FIFO). The Pi encoder emits frames in capture order with no
    B-frames. --check verifies it on real hardware: encoder_skew catches a slip mid-stream, and
    leftover metadata at the end catches a frame the encoder never emitted.

    Disk writes happen on a writer thread: an SD-card stall inside outputframe backs up the
    encoder until the camera runs out of buffers and drops frames (seen on the Pi, 2026-12-07).
    ponytail: the queue is unbounded (~1 MB/s of H.264), fine for stalls of seconds; a dead disk
    grows RAM until the process is stopped.

    Rolling recording (issue #6): the run is written as numbered segments <stem>_0001.h264/.jsonl,
    each starting on a keyframe so it decodes on its own. Past keep_segments the oldest is deleted,
    so the SD card holds the last few minutes whatever happens to the network.
    ponytail: no in-memory ring buffer; the segments on disk already hold the last minutes. Add one
    when the server learns to ask a Pi to resend the frames it missed.
    """

    def __init__(self, stem, camera_id, publisher=None, segment_frames=None, keep_segments=None):
        super().__init__()
        self.camera_id = camera_id
        # ZeroMQ PUB socket or None. Used only from the encoder thread (outputframe); PUB send
        # never blocks: past the high-water mark it drops, and the server sees the frame_number gap.
        self.publisher = publisher
        self.published = 0
        self.pending = collections.deque()  # filled by on_request in the camera thread
        self.stem = stem
        self.segment_frames = segment_frames  # None: one segment for the whole run
        self.keep_segments = keep_segments  # None: never delete
        self.segments = []  # stems of the segments still on disk, oldest first
        self.segment_count = 0
        self.segment_written = 0  # frames in the current segment
        self.h264 = self.meta = None
        self._next_segment()
        self.frame_number = 0
        self.unmatched = 0
        self.sensor_ts = []
        self.durations = []
        self.encoder_ts = []
        self.max_backlog = 0  # deepest the write queue got; shows how long the disk stalled
        self.writes = queue.Queue()
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.writer.start()

    def on_request(self, request):
        """Picamera2 pre_callback: runs before the request is handed to the encoder."""
        m = request.get_metadata()
        self.pending.append((m["SensorTimestamp"], m["ExposureTime"], m["FrameDuration"]))

    def outputframe(self, frame, keyframe=True, timestamp=None, *args, **kwargs):
        if self.pending:
            sensor_ts, exposure_us, duration_us = self.pending.popleft()
            self.sensor_ts.append(sensor_ts)
            self.durations.append(duration_us)
            self.encoder_ts.append(timestamp)
        else:  # keep the video, flag the frame; --check fails on it
            sensor_ts = exposure_us = duration_us = None
            self.unmatched += 1
        line = {
            "camera_id": self.camera_id,
            "frame_number": self.frame_number,
            "sensor_timestamp_ns": sensor_ts,
            "exposure_us": exposure_us,
            "frame_duration_us": duration_us,
            "keyframe": keyframe,
            "size": len(frame),
        }
        payload = bytes(frame)  # copy: the encoder may reuse its buffer
        if self.publisher is not None and sensor_ts is not None:  # unmatched: no header to send
            header = FrameHeader(
                camera_id=CameraId(self.camera_id),
                frame_number=self.frame_number,
                sensor_timestamp_ns=sensor_ts,
                exposure_us=exposure_us,
                frame_duration_us=duration_us,
            )
            self.publisher.send_multipart(pack(header, payload))
            self.published += 1
        self.writes.put((payload, line))
        self.max_backlog = max(self.max_backlog, self.writes.qsize())
        self.frame_number += 1

    def _next_segment(self):
        """Close the current segment, open the next and delete any past keep_segments."""
        if self.h264 is not None:
            self.h264.close()
            self.meta.close()
        self.segment_count += 1
        seg = f"{self.stem}_{self.segment_count:04d}"
        self.segments.append(seg)
        self.h264 = open(f"{seg}.h264", "wb")
        self.meta = open(f"{seg}.jsonl", "w")
        self.segment_written = 0
        while self.keep_segments and len(self.segments) > self.keep_segments:
            old = self.segments.pop(0)
            for suffix in (".h264", ".jsonl"):
                pathlib.Path(old + suffix).unlink(missing_ok=True)

    def _write_loop(self):
        while (item := self.writes.get()) is not None:
            frame, line = item
            full = self.segment_frames and self.segment_written >= self.segment_frames
            if full and line["keyframe"]:  # cut only at a keyframe: every segment decodes alone
                self._next_segment()
            self.h264.write(frame)
            self.meta.write(json.dumps(line) + "\n")
            self.segment_written += 1

    def stop(self):
        getattr(super(), "stop", lambda: None)()  # no base Output off the Pi (tests)
        self.writes.put(None)  # flush everything queued, then close
        self.writer.join()
        self.h264.close()
        self.meta.close()


def sample_clocks():
    """Sensor timestamps are on a Pi kernel clock, chrony steers the wall clock; log both."""
    return {
        "monotonic_ns": time.clock_gettime_ns(time.CLOCK_MONOTONIC),
        "boottime_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME),
        "realtime_ns": time.clock_gettime_ns(time.CLOCK_REALTIME),
    }


STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def stop_on_signals():
    """Turn Ctrl-C, kill and a closed terminal into KeyboardInterrupt, so the recording is closed.

    Without this only SIGINT stopped cleanly: SIGTERM or SIGHUP killed the process with the
    current segment's .jsonl still in its write buffer (about 50 frames lost, seen 2026-12-07).
    SIGINT is set too because a background job started from a script inherits it as ignored.
    After the first signal the rest are ignored, so a second Ctrl-C can't cut the flush short;
    kill -9 still works if the camera ever hangs on stop.
    """

    def handler(signum, frame):
        for s in STOP_SIGNALS:
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt

    for s in STOP_SIGNALS:
        signal.signal(s, handler)


def video_config(picam2, cfg, controls):
    size = tuple(cfg["sensor"]["size"])
    return picam2.create_video_configuration(
        main={"size": size, "format": "YUV420"},
        sensor={"output_size": size, "bit_depth": cfg["sensor"]["bit_depth"]},
        controls=controls,
    )


def print_auto_values(picam2, cfg):
    """Let AGC/AWB settle at the fixed exposure, then print values to paste into node.yaml."""
    duration = frame_duration_us(cfg["sensor"]["fps"])
    controls = {
        "ExposureTime": cfg["controls"]["exposure_us"],  # fixed shutter; AGC adjusts gain only
        "FrameDurationLimits": (duration, duration),
    }
    picam2.configure(video_config(picam2, cfg, controls))
    picam2.start()
    time.sleep(3)
    m = picam2.capture_metadata()
    picam2.stop()
    print("controls:")
    print(f"  exposure_us: {m['ExposureTime']}")
    print(f"  analogue_gain: {m['AnalogueGain']:.2f}")
    print(f"  colour_gains: [{m['ColourGains'][0]:.3f}, {m['ColourGains'][1]:.3f}]")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--camera-id", choices=CAMERA_IDS, default="side_left")
    p.add_argument("--config", default=ROOT / "config" / "node.yaml")
    p.add_argument("--out", default=ROOT / "data" / "raw")
    p.add_argument("--check", type=float, metavar="SECONDS", help="record, then report timing")
    p.add_argument("--auto", action="store_true", help="print AE/AWB values and exit")
    p.add_argument("--publish", metavar="ENDPOINT", help="stream frames, e.g. tcp://*:5555")
    p.add_argument("--control", metavar="ENDPOINT", help="take mode requests, e.g. tcp://*:5556")
    p.add_argument("--mode", choices=MODES, default="game", help="exposure mode at start")
    args = p.parse_args()
    cfg = load_config(args.config, args.camera_id)

    from picamera2 import Picamera2
    from picamera2.encoders import H264Encoder

    picam2 = Picamera2()
    if args.auto:
        return print_auto_values(picam2, cfg)

    controls = supported(mode_controls(cfg, args.mode), picam2.camera_controls)
    picam2.configure(video_config(picam2, cfg, controls))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{args.camera_id}_{time.strftime('%Y%m%d_%H%M%S')}"
    session = {
        "camera_id": args.camera_id,
        "mode": args.mode,  # a later switch shows in each frame's exposure_us
        "config": cfg,
        "clocks": sample_clocks(),
    }
    pathlib.Path(f"{stem}.session.json").write_text(json.dumps(session, indent=1))

    publisher = None
    if args.publish:
        import zmq

        publisher = zmq.Context.instance().socket(zmq.PUB)
        publisher.setsockopt(zmq.SNDHWM, cfg["publish"]["hwm_frames"])
        publisher.bind(args.publish)
        print(f"publishing on {args.publish}")
    control = None  # (thread, stop)
    if args.control:
        import zmq

        socket = zmq.Context.instance().socket(zmq.REP)
        socket.bind(args.control)
        modes = ModeControl(picam2, cfg, args.camera_id, args.mode, picam2.camera_controls)
        stop = threading.Event()
        control = threading.Thread(target=modes.serve, args=(socket, stop), daemon=True), stop
        control[0].start()
        print(f"taking mode requests on {args.control} (mode {args.mode})")
    rec = cfg["recording"]
    recorder = FrameRecorder(
        stem,
        args.camera_id,
        publisher,
        segment_frames=round(rec["segment_s"] * cfg["sensor"]["fps"]),
        keep_segments=math.ceil(rec["keep_s"] / rec["segment_s"]),
    )
    picam2.pre_callback = recorder.on_request
    encoder = H264Encoder(
        bitrate=cfg["encoder"]["bitrate"],
        repeat=True,  # SPS/PPS before every keyframe, so a stream can be joined mid-way
        iperiod=cfg["encoder"]["keyframe_interval"],
    )
    stop_on_signals()
    picam2.start_recording(encoder, recorder)  # starts the encoder before the camera
    print(f"recording {stem}_NNNN.h264, {rec['segment_s']} s segments (Ctrl-C to stop)")
    try:
        if args.check:
            time.sleep(args.check)
        else:
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop_recording()
        if control is not None:
            control[1].set()
            control[0].join()
        if publisher is not None:
            publisher.close(linger=1000)  # deliver the tail if a server is there, never hang
            print(f"published {recorder.published} frame(s)")

    if args.check:
        stats = frame_stats(
            recorder.sensor_ts,
            recorder.encoder_ts,
            recorder.durations,
            cfg["check"]["gap_factor"],
        )
        for k, v in stats.items():
            print(f"{k:>18}: {v:.3f}" if isinstance(v, float) else f"{k:>18}: {v}")
        print(f"{'max_write_backlog':>18}: {recorder.max_backlog} frame(s)")
        failures = check_failures(stats, cfg, recorder.unmatched, len(recorder.pending))
        print("PASS" if not failures else "FAIL: " + "; ".join(failures))
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
