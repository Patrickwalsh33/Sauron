"""Stage 2: frame times on the server clock, the LED-flash offset check, and camera geometry.

Architecture §7 stage 2, issue #13.

Clock: libcamera's SensorTimestamp is the Pi's CLOCK_MONOTONIC at the start of the first row's
exposure. chrony (#7) steers the Pi's wall clock (CLOCK_REALTIME) to the server, and each
recording's <stem>.session.json samples both clocks at once, so

    server time = sensor timestamp + (realtime - monotonic) + exposure / 2 + per-camera correction

The correction comes from a shared LED flash at the start of a session (sync-check). A rolling
shutter reads rows one after another, so the row where a flash first appears times it to well
under a frame:
    python main.py sync-check data/raw/side_left_<t>_0001.jsonl data/raw/side_right_<t>_0001.jsonl
The first flash sets each camera's correction; every later flash must agree within max_spread_ms.

ponytail: one clock sample per recording. Fine because chrony slews both clocks together; a
clock step mid-session would need a fresh sample. Live ingest has no session.json yet: send the
sample with the stream when live sync is needed.
"""

import argparse
import json
import pathlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import cv2
import numpy as np

from lib.config import CONFIG_DIR, CameraConfig, read_yaml
from lib.contracts import CameraId, Frame, FrameHeader

NS_PER_US = 1000
MIN_ROWS = 8  # a flash must light at least this many rows at the bottom, so noise can't trigger


def load_settings(path=CONFIG_DIR / "sync.yaml") -> dict:
    return read_yaml(path)


def load_line_time_ns(path=CONFIG_DIR / "sync.yaml") -> float:
    """The time between one sensor row and the next (line_time_us in config/sync.yaml)."""
    return load_settings(path)["line_time_us"] * NS_PER_US


def session_path(jsonl: pathlib.Path) -> pathlib.Path:
    """<camera>_<date>_<time>_NNNN.jsonl (a segment) -> <camera>_<date>_<time>.session.json."""
    stem = re.sub(r"_\d{4}$", "", jsonl.stem)
    return jsonl.with_name(f"{stem}.session.json")


def clock_offset_ns(session: dict) -> int:
    """Pi monotonic -> Pi wall clock (= server clock, via chrony), from the session's sample."""
    clocks = session["clocks"]
    return clocks["realtime_ns"] - clocks["monotonic_ns"]


def frame_time_ns(header: FrameHeader, offset_ns: int, correction_ns: int = 0) -> int:
    """Exposure midpoint of the frame's first row, on the server clock.

    Rows are read ~line_time_us apart (~20 ms top to bottom): for anything found in the image,
    use detection_time_ns with its row.
    """
    mid = header.exposure_us * NS_PER_US // 2
    return header.sensor_timestamp_ns + offset_ns + mid + correction_ns


def detection_time_ns(
    header: FrameHeader, row: float, offset_ns: int, line_time_ns: float, correction_ns: int = 0
) -> int:
    """Exposure midpoint of one raw image row, on the server clock (#72).

    The rolling shutter starts each row's exposure row * line_time after row 0's, so a ball near
    the bottom of a 972-row frame is seen ~20 ms after the frame's first-row time (~30 cm at
    20 m/s). row is the RAW image row, before undistortion: the sensor reads out raw rows.
    """
    return frame_time_ns(header, offset_ns, correction_ns) + round(row * line_time_ns)


@dataclass(frozen=True)
class FrameClock:
    """Puts what a camera saw on the server clock: one per session, shared by the detectors.

    offsets_ns: Pi monotonic -> server clock per camera (clock_offset_ns of its session.json).
    corrections_ns: per-camera LED-flash correction from sync-check; missing means 0.
    line_time_ns: time between one sensor row and the next (line_time_us in config/sync.yaml).
    """

    offsets_ns: Mapping[CameraId, int]
    line_time_ns: float
    corrections_ns: Mapping[CameraId, int] = field(default_factory=dict)

    def time_ns(self, header: FrameHeader, row: float = 0.0) -> int:
        """Return the server-clock time of one raw image row of this frame (row 0 by default)."""
        camera = header.camera_id
        return detection_time_ns(
            header,
            row,
            self.offsets_ns[camera],
            self.line_time_ns,
            self.corrections_ns.get(camera, 0),
        )


def flash_onsets_ns(
    frames: Iterable[Frame], offset_ns: int, line_time_ns: float, jump: float
) -> list[tuple[int, bool]]:
    """(server-clock time, exact) for each flash switching on, timed by its first lit row.

    Row r of a frame collects light from ts + r*L to ts + r*L + E. A flash switching on at T
    lights the rows whose exposure ends after T, so the first lit row r0 gives T ~ ts + r0*L + E.
    If the whole frame is lit (r0 = 0) the flash came in the gap between frames (~1.3 ms, about
    1 flash in 16): not exact, so the check leaves it out. The flash must go dark again before
    the next one counts.
    """
    onsets, previous, lit = [], None, False
    for frame in frames:
        rows = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY).mean(axis=1)
        if previous is not None:
            change = rows - previous
            brighter = change > jump
            # share of rows lit from each row to the bottom; the flash stays on, so it lights a
            # block that runs to the last row
            below = np.cumsum(brighter[::-1])[::-1] / np.arange(len(rows), 0, -1)
            ok = brighter & (below > 0.9) & (np.arange(len(rows)) <= len(rows) - MIN_ROWS)
            starts = np.flatnonzero(ok)  # first lit row of a block reaching the bottom
            if not lit and len(starts):
                r0 = int(starts[0])
                h = frame.header
                t = h.sensor_timestamp_ns + r0 * line_time_ns + h.exposure_us * NS_PER_US
                onsets.append((round(t) + offset_ns, r0 > 0))
                lit = True
            elif lit and (change < -jump).mean() > 0.5:  # flash went dark
                lit = False
        previous = rows
    return onsets


def exact_flashes(onsets: dict[CameraId, list[tuple[int, bool]]]) -> list[dict[CameraId, int]]:
    """Flashes every camera timed exactly, as {camera: time}, in order.

    ponytail: pairs flashes by order, so every camera must see every flash (a few seconds apart).
    """
    shared_count = min(len(sightings) for sightings in onsets.values())
    exact = []
    for index in range(shared_count):
        sightings = {camera: times[index] for camera, times in onsets.items()}
        if all(is_exact for _, is_exact in sightings.values()):
            exact.append({camera: time_ns for camera, (time_ns, _) in sightings.items()})
    return exact


def corrections_ns(flashes: list[dict[CameraId, int]]) -> dict[CameraId, int]:
    """Per-camera correction that puts every camera's first flash at the reference camera's."""
    first = flashes[0]
    ref = sorted(first)[0]
    return {cam: first[ref] - t for cam, t in first.items()}


def spreads_ns(flashes: list[dict[CameraId, int]], corrections: dict[CameraId, int]) -> list[int]:
    """After correction, the spread across cameras of every later flash."""
    spreads = []
    for flash in flashes[1:]:
        corrected = [t + corrections[cam] for cam, t in flash.items()]
        spreads.append(max(corrected) - min(corrected))
    return spreads


def projections(cameras: dict[CameraId, CameraConfig]) -> dict[CameraId, np.ndarray]:
    """P = K [R | t] per camera, for undistorted pixels (what server.pipeline takes)."""
    return {cam: config.projection_matrix for cam, config in cameras.items()}


def main():
    p = argparse.ArgumentParser(description="Stage 2: check camera clock offsets with LED flashes")
    p.add_argument("recordings", nargs="+", type=pathlib.Path, help="one <stem>.jsonl per camera")
    p.add_argument("--settings", type=pathlib.Path, default=CONFIG_DIR / "sync.yaml")
    args = p.parse_args()
    settings = load_settings(args.settings)

    from server.ingest.ingest import frames_from  # pulls in PyAV only when run

    onsets = {}
    for jsonl in args.recordings:
        offset = clock_offset_ns(json.loads(session_path(jsonl).read_text()))
        cam = json.loads(jsonl.open().readline())["camera_id"]
        onsets[cam] = flash_onsets_ns(
            frames_from(jsonl), offset, settings["line_time_us"] * NS_PER_US, settings["flash_jump"]
        )
        print(f"{cam}: {len(onsets[cam])} flash(es), clock offset {offset / 1e9:.6f} s")
    flashes = exact_flashes(onsets) if len(onsets) > 1 else []
    if len(flashes) < 2:
        raise SystemExit("FAIL: need two cameras sharing at least two exactly timed flashes")

    corrections = corrections_ns(flashes)
    for cam, c in corrections.items():
        print(f"{cam}: correction {c / 1e6:+.3f} ms")
    spreads = spreads_ns(flashes, corrections)
    print("later flashes, spread after correction: " + ", ".join(f"{s / 1e6:.3f}" for s in spreads))
    worst = max(spreads) / 1e6
    if worst > settings["max_spread_ms"]:
        print(f"FAIL: {worst:.3f} ms > {settings['max_spread_ms']} ms")
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
