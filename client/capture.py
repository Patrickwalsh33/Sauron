"""Capture, record and publish frames on a Raspberry Pi camera node."""

import argparse
import json
import math
import pathlib
import signal
import sys
import threading
import time

from client.camera_controls import FLICKER_MANUAL as FLICKER_MANUAL
from client.camera_controls import (
    MODES,
    ModeControl,
    frame_duration_us,
    load_config,
    mode_controls,
    supported,
)
from client.camera_controls import camera_controls as camera_controls
from client.capture_timing import check_failures, frame_stats
from client.frame_recorder import FrameRecorder

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAMERA_IDS = ("side_left", "side_right")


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
    p.add_argument("--out", default=ROOT / "data" / "raw", help="record here (not with --publish)")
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
    stem = None  # streaming: nothing on the SD card, the server records on the computer
    if not args.publish:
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
    if stem is not None:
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
