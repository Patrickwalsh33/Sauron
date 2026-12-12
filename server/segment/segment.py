"""Stage 3: find each serve in the stream and cut a clip around it (architecture §7, #18).

A cheap watcher, so the heavy stages (ball detector, pose, fit) only run on 1-2 s per serve:

1. Only the box behind the service line is watched (floor up to roi_height_m), projected into
   each camera's image with its pose, on frames shrunk by `downscale`.
2. Each frame, the ball is the biggest ball-shaped yellow blob that differs from a running
   background (stage 4's colour/shape filter), so a ball lying still doesn't count.
3. A serve starts with a drop then a bounce: the ball moves down the image min_fall_frames
   running, then up min_rise_frames running. Carrying or rolling a ball rarely does that.
4. It ends when the ball has left the box (crossed the service line after the hit) for
   end_missing_frames, or max_serve_s after the drop.

Either camera can trigger; triggers within merge_s are one serve. Each serve's clip runs from
seconds_before_drop before the drop to seconds_after_service_line after the end, from both
cameras:
    python main.py segment data/sessions/<session> --out data/serves
"""

import argparse
import pathlib
from collections.abc import Iterable

import numpy as np

from lib.config import (
    BallDetectionSettings,
    CameraConfig,
    CourtConfig,
    SegmentationSettings,
    load_camera_configs,
    load_court_config,
    load_judge_config,
)
from lib.contracts import CameraId, Frame
from server.segment.watcher import ServeWatcher as ServeWatcher
from server.segment.watcher import roi_mask as roi_mask
from server.segment.watcher import scaled as scaled

NS_PER_S = 1_000_000_000


def merge(
    serves: dict[CameraId, list[tuple[int, int]]],
    offsets_ns: dict[CameraId, int],
    settings: SegmentationSettings,
) -> list[dict[CameraId, tuple[int, int]]]:
    """One clip window per serve, per camera on its own clock, from every camera's triggers.

    Triggers go onto the server clock (offsets from stage 2), merge when within merge_s, and the
    window is padded by seconds_before_drop / seconds_after_service_line.
    """
    events = sorted(
        (d + offsets_ns[c], e + offsets_ns[c]) for c, ss in serves.items() for d, e in ss
    )
    merged: list[list[int]] = []
    for d, e in events:
        if merged and d - merged[-1][1] <= settings.merge_s * NS_PER_S:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([d, e])
    before = round(settings.seconds_before_drop * NS_PER_S)
    after = round(settings.seconds_after_service_line * NS_PER_S)
    return [
        {c: (d - before - offsets_ns[c], e + after - offsets_ns[c]) for c in offsets_ns}
        for d, e in merged
    ]


def find_serves(
    frames: Iterable[Frame],
    cameras: dict[CameraId, CameraConfig],
    court: CourtConfig,
    ball: BallDetectionSettings,
    settings: SegmentationSettings,
    offsets_ns: dict[CameraId, int] | None = None,
) -> list[dict[CameraId, tuple[int, int]]]:
    """Run a watcher per camera over the stream; return one clip window per serve.

    Each Pi's sensor clock counts from its own boot, so cameras can be hours apart. Without
    offsets (stage 2's need a Pi clock sample a server session doesn't have yet) they are
    estimated from arrival order: frames arriving together were captured within a few ms, so
    the median timestamp difference to the reference camera's latest frame is the offset.
    ponytail: tens of ms accurate, plenty for merge_s and 0.5 s padding; not for 3D sync.
    """
    last_ns: dict[CameraId, int] = {}
    differences: dict[CameraId, list[int]] = {cam: [] for cam in cameras}
    ref = sorted(cameras)[0]
    watchers = {
        cam: ServeWatcher(
            roi_mask(c, court, settings.roi_height_m, settings.downscale), ball, settings
        )
        for cam, c in cameras.items()
    }
    for frame in frames:
        cam, t = frame.header.camera_id, frame.header.sensor_timestamp_ns
        if cam not in watchers:
            continue
        watchers[cam].feed(frame)
        last_ns[cam] = t
        if ref in last_ns:
            differences[cam].append(last_ns[ref] - t)
    for w in watchers.values():
        w.finish()
    if offsets_ns is None:
        offsets_ns = {c: int(np.median(d)) if d else 0 for c, d in differences.items()}
    return merge({c: w.serves for c, w in watchers.items()}, offsets_ns, settings)


def main():
    p = argparse.ArgumentParser(description="Stage 3: find serves and cut a clip for each")
    p.add_argument("session", type=pathlib.Path, help="a recorded session folder (ingest output)")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/serves"))
    args = p.parse_args()
    config = load_judge_config()

    from server.ingest.ingest import frames_from  # pulls in PyAV only when run
    from server.publish.store import save_replay_clip

    windows = find_serves(
        frames_from(args.session),
        load_camera_configs(),
        load_court_config(),
        config.ball_detection,
        config.segmentation,
    )
    for i, window in enumerate(windows, 1):
        folder = args.out / f"{args.session.name}_serve{i:03d}"
        save_replay_clip(args.session, folder, window)
        spans = ", ".join(f"{c} {(e - s) / NS_PER_S:.2f} s" for c, (s, e) in window.items())
        print(f"serve {i}: {folder} ({spans})")
    print(f"{len(windows)} serve(s) found")


if __name__ == "__main__":
    main()
