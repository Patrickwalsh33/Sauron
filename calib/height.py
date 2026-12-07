"""Height check: a stationary ball's triangulated height against a tape (architecture §8, #14).

M1 exit: within ±1 cm at every measured height. It tests the whole geometry chain at once:
lens (#11), pose (#12/#69), undistortion and triangulation (#13).

1. Mark a pole every 10 cm. Hold the ball still against it at a few heights, low to high,
   2+ s at each, measured to the ball's CENTRE. Move it quickly between heights.
2. Record both cameras at once, then:
       python main.py height-check <side_left>_0001.jsonl <side_right>_0001.jsonl \\
           --heights 0.30 0.60 0.90 1.20
   Heights in metres, in the order they were held.
"""

import argparse
import json
import pathlib
from collections.abc import Iterable

import numpy as np

from common.config import CONFIG_DIR, load_camera_configs, load_judge_config, read_yaml
from common.contracts import CameraId, Frame
from common.geometry import triangulate
from server.detect.ball import find_ball
from server.sync.sync import undistort


def ball_track(frames: Iterable[Frame], settings) -> list[tuple[float, float] | None]:
    """The ball's raw pixel centre in every frame, or None.

    ponytail: reuses stage 4's yellow + shape filter with a black background, so the "moving"
    test always passes: the ball is held still here, and a median background would swallow it.
    """
    track, black = [], None
    for frame in frames:
        if black is None:
            black = np.zeros_like(frame.image)
        found = find_ball(frame, black, settings)
        track.append(found.uv if found else None)
    return track


def holds(track: list, still_px: float, min_frames: int) -> list[np.ndarray]:
    """Median pixel of each run of at least min_frames detections that stay within still_px."""
    found, run = [], []

    def close():
        if len(run) >= min_frames:
            found.append(np.median(run, axis=0))
        run.clear()

    for uv in track:
        if (
            uv is not None
            and run
            and np.linalg.norm(np.subtract(uv, np.median(run, axis=0))) > still_px
        ):
            close()
        if uv is None:
            close()
        else:
            run.append(uv)
    close()
    return found


def triangulate_holds(cameras: dict, held: dict[CameraId, list[np.ndarray]]) -> list[np.ndarray]:
    """World position of each hold.

    ponytail: pairs holds by order, so both cameras must see every hold.
    """
    counts = {cam: len(h) for cam, h in held.items()}
    if len(set(counts.values())) != 1:
        raise SystemExit(f"FAIL: cameras saw different numbers of holds {counts}")
    points = []
    for i in range(next(iter(counts.values()))):
        projections = [cameras[cam].projection_matrix for cam in held]
        pixels = [tuple(undistort(cameras[cam], held[cam][i])[0]) for cam in held]
        points.append(triangulate(projections, pixels))
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recordings", nargs=2, type=pathlib.Path, help="one <stem>.jsonl per camera")
    p.add_argument("--heights", nargs="+", type=float, required=True, help="metres, in order")
    args = p.parse_args()
    settings = read_yaml(CONFIG_DIR / "calibration.yaml")["height"]
    ball = load_judge_config().ball_detection
    cameras = load_camera_configs()

    from calib.lens import frames_from  # pulls in ingest/PyAV only when run

    held = {}
    for jsonl in args.recordings:
        cam = CameraId(json.loads(jsonl.open().readline())["camera_id"])
        if "PLANNED" in (CONFIG_DIR / "cameras" / f"{cam}.yaml").read_text():
            print(
                f"warning: {cam} still has the PLANNED placeholder pose; calibrate it first (#69)"
            )
        held[cam] = holds(
            ball_track(frames_from(jsonl), ball), settings["still_px"], settings["min_frames"]
        )
        print(f"{cam}: {len(held[cam])} hold(s)")

    points = triangulate_holds(cameras, held)
    if len(points) != len(args.heights):
        raise SystemExit(f"FAIL: {len(points)} holds found, {len(args.heights)} heights given")
    errors = []
    for (x, y, z), want in zip(points, args.heights, strict=True):
        errors.append(z - want)
        print(
            f"tape {want:.3f} m  measured {z:.3f} m  error {100 * (z - want):+.1f} cm"
            f"  (x {x:+.2f}, y {y:+.2f})"
        )
    worst = max(abs(e) for e in errors)
    if worst > settings["max_error_m"]:
        print(f"FAIL: worst error {100 * worst:.1f} cm > {100 * settings['max_error_m']:.0f} cm")
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
