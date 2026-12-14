"""Turn saved serves into ball clips to label: the frames where the ball gets lost, hand-clicked.

    python -m tools.train.serves_to_clips [serve id ...] [--count 30]

For each serve (default: the newest --count in data/serves/ with a replay) and each camera, a
clip folder in ball-clips/ named <side>_<serve id>, as the ball labelling page makes them:
    video.mp4    the serve's own H.264 frames, copied without re-encoding (~2.7 MB a camera):
                 the network trains on exactly the pictures the server sees live
    frames.json  the frames to click: every frame within NEAR_FRAMES of the hit and the bounce
                 (where the ball blurs or sits in the floor's shadow), and every EVERY_NTH else
    frames/      those frames as JPEGs (not in git)
No ball is pre-filled: every label is a click. Serves left unconverted stay a fair test set:
re-judge them after training to see if the ball is found at the hit more often.
"""

import argparse
import fractions
import json
import pathlib
import tempfile

import av
import cv2

from lib.config import load_judge_config
from lib.contracts import BallDetection2D, CameraId
from server.calib.ball_labels import CLIPS_FOLDER, FRAMES, VIDEO, ClipFrame, write_clip
from server.ingest.ingest import frames_from, replay
from server.publish.clips import OFFSETS_FILE
from server.publish.live_judge import LIVE_HIT_FILE
from server.segment.serve_machine import watch_serve
from server.session_frames import shared_time_ns
from server.sync.arrival import arrival_offsets_ns

SERVES = CLIPS_FOLDER.parent / "data" / "serves"
NEAR_FRAMES = 5  # ±0.1 s at 46 fps round each moment
EVERY_NTH = 9  # the rest of the flight, and frames with no ball
CAMERA_FPS = 46


def moments_ns(serve: pathlib.Path, offsets_ns: dict) -> list[int]:
    """The hit and the bounce on the shared clock: the live trigger's hit, and each camera's hit
    and bounce as the serve state machine finds them in the saved sightings."""
    found = []
    if (serve / LIVE_HIT_FILE).exists():
        found.append(json.loads((serve / LIVE_HIT_FILE).read_text())["t_ns"])
    record = json.loads((serve / "serve.json").read_text())
    detections = [
        BallDetection2D(CameraId(d["camera_id"]), d["t_ns"], tuple(d["uv"]), d["confidence"], None)
        for d in record["detections"]
    ]
    if detections:
        seen = watch_serve(detections, load_judge_config().serve_machine)
        for hit in seen.hits.values():
            found += [hit.contact_t_ns] + ([hit.bounce_t_ns] if hit.bounce_t_ns else [])
    return [each for each in found if each is not None]


def picked(times_ns: list[int], moments: list[int]) -> list[int]:
    """Indices of the frames to label: near each moment, and every EVERY_NTH elsewhere."""
    near = set()
    for moment in moments:
        closest = min(range(len(times_ns)), key=lambda i: abs(times_ns[i] - moment))
        near.update(range(max(closest - NEAR_FRAMES, 0), closest + NEAR_FRAMES + 1))
    return [i for i in range(len(times_ns)) if i in near or i % EVERY_NTH == 0]


def copy_video(payloads: list[bytes], path: pathlib.Path) -> None:
    """The camera's H.264 frames into an MP4, re-timed at CAMERA_FPS, without re-encoding."""
    with tempfile.TemporaryDirectory() as folder:
        raw = pathlib.Path(folder) / "camera.h264"
        raw.write_bytes(b"".join(payloads))
        source = av.open(str(raw), format="h264")
        target = av.open(str(path), "w")
        stream = target.add_stream_from_template(source.streams.video[0])
        stream.time_base = fractions.Fraction(1, CAMERA_FPS)
        index = 0
        for packet in source.demux(source.streams.video[0]):
            if packet.size == 0:
                continue
            packet.pts = packet.dts = index
            packet.time_base, packet.stream = stream.time_base, stream
            target.mux(packet)
            index += 1
        target.close()
        source.close()


def frame_count(video: pathlib.Path) -> int:
    """Frames OpenCV decodes from the video: the trainer reads it the same way."""
    capture, count = cv2.VideoCapture(str(video)), 0
    while capture.grab():
        count += 1
    return count


def convert(serve: pathlib.Path) -> list[str]:
    """Make both cameras' clips of one serve; the names made (none if they exist already)."""
    recording = serve / "replay"
    messages = list(replay(recording))
    camera_ids = sorted({message.header.camera_id for message in messages})
    if (serve / OFFSETS_FILE).exists():
        saved = json.loads((serve / OFFSETS_FILE).read_text())
        offsets_ns = {CameraId(key): value for key, value in saved.items()}
    else:  # judged before offsets were saved
        offsets_ns = arrival_offsets_ns([m.header for m in messages], camera_ids)
    moments = moments_ns(serve, offsets_ns)
    decoded = list(frames_from(recording))
    made = []
    for camera_id in camera_ids:
        side = str(camera_id).removeprefix("side_")
        folder = CLIPS_FOLDER / f"{side}_{serve.name}"
        if (folder / FRAMES).exists():
            continue
        payloads = [m.payload for m in messages if m.header.camera_id == camera_id]
        frames = [frame for frame in decoded if frame.header.camera_id == camera_id]
        if len(frames) != len(payloads):  # a lost frame: indices would not line up
            print(f"  {folder.name}: skipped, {len(payloads) - len(frames)} frames undecodable")
            continue
        folder.mkdir(parents=True)
        copy_video(payloads, folder / VIDEO)
        if frame_count(folder / VIDEO) != len(frames):
            raise RuntimeError(f"{folder.name}: the video's frames do not line up with its times")
        times = [shared_time_ns(frame, offsets_ns) for frame in frames]
        kept = picked(times, moments)
        clip_frames = [ClipFrame(i, frames[i].header.sensor_timestamp_ns) for i in kept]
        write_clip(folder, [frames[i].image for i in kept], clip_frames)
        made.append(f"{folder.name} ({len(kept)} frames to label)")
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("serves", nargs="*", help="serve ids, e.g. live_20261214_155924")
    parser.add_argument("--count", type=int, default=30, help="without ids: the newest this many")
    arguments = parser.parse_args()
    if arguments.serves:
        serves = [SERVES / name for name in arguments.serves]
    else:
        judged = [path.parent for path in SERVES.glob("*/serve.json")]
        serves = sorted((s for s in judged if (s / "replay").is_dir()), reverse=True)
        serves = serves[: arguments.count]
    for serve in serves:
        for name in convert(serve):
            print(f"{serve.name}: {name}")


if __name__ == "__main__":
    main()
