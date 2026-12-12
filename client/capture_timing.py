import statistics
from itertools import pairwise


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
