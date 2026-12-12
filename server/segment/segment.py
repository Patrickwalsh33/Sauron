"""Find serve windows from a falling ball, its bounce and its exit from the service box."""

import argparse
import pathlib
from collections.abc import Iterable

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
from server.sync.arrival import ArrivalClock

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
    watchers = {
        cam: ServeWatcher(
            roi_mask(c, court, settings.roi_height_m, settings.downscale), ball, settings
        )
        for cam, c in cameras.items()
    }

    clock = ArrivalClock(list(cameras))
    for frame in frames:
        watcher = watchers.get(frame.header.camera_id)
        if watcher is not None:
            watcher.feed(frame)
            if offsets_ns is None:
                clock.observe(frame.header)
    if offsets_ns is None:
        offsets_ns = clock.offsets_ns()
    for watcher in watchers.values():
        watcher.finish()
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
