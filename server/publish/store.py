"""Stage 8 storage: one folder per serve, with every stage's output and a replay clip.

<serve folder>/serve.json      detections, ball segments, skeletons, contact and verdict
<serve folder>/replay/         both cameras' raw H.264 + headers, in the session format,
                               so ingest's replay() plays it back like any session
"""

import collections
import json
import pathlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from common.config import StorageSettings
from common.contracts import (
    BallDetection2D,
    BallSegment3D,
    CameraId,
    Contact,
    FrameMessage,
    Skeleton3D,
    Verdict,
)
from common.serialisation import JsonRecord
from server.ingest.ingest import SessionRecorder, is_keyframe, replay

SERVE_FILE = "serve.json"
NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, eq=False)
class ServeRecord(JsonRecord):
    """Everything the pipeline found for one serve; the 3D replay (#36) reads this."""

    serve_id: str
    detections: list[BallDetection2D]
    segments: list[BallSegment3D]
    skeletons: list[Skeleton3D]
    contact: Contact | None
    verdict: Verdict


def save_serve(record: ServeRecord, folder: pathlib.Path) -> None:
    """Write the serve record to folder/serve.json."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SERVE_FILE).write_text(json.dumps(record.as_dict(), indent=1) + "\n")


def load_serve(folder: pathlib.Path) -> ServeRecord:
    """Return the serve record saved in folder."""
    return ServeRecord.from_dict(json.loads((folder / SERVE_FILE).read_text()))


def replay_window_ns(
    drop_ns: int, service_line_ns: int, settings: StorageSettings
) -> tuple[int, int]:
    """Return the replay clip's start and end around the drop and the service-line crossing."""
    start_ns = drop_ns - round(settings.replay_seconds_before_drop * NANOSECONDS_PER_SECOND)
    end_ns = service_line_ns + round(
        settings.replay_seconds_after_service_line * NANOSECONDS_PER_SECOND
    )
    return start_ns, end_ns


def clip_messages(
    messages: Iterable[FrameMessage], window_by_camera: dict[CameraId, tuple[int, int]]
) -> Iterator[FrameMessage]:
    """Yield each camera's frames in its window, from the keyframe before so the clip decodes.

    Windows are in each camera's own sensor time: each Pi has its own clock until stage 2.
    """
    since_keyframe = collections.defaultdict(list)
    for message in messages:
        camera_id = message.header.camera_id
        if camera_id not in window_by_camera:
            continue
        start_ns, end_ns = window_by_camera[camera_id]
        time_ns = message.header.sensor_timestamp_ns
        if time_ns > end_ns:
            continue
        if time_ns < start_ns:
            if is_keyframe(message.payload):
                since_keyframe[camera_id] = []
            since_keyframe[camera_id].append(message)
            continue
        yield from since_keyframe.pop(camera_id, [])
        yield message


def save_replay_clip(
    session: pathlib.Path,
    folder: pathlib.Path,
    window_by_camera: dict[CameraId, tuple[int, int]],
) -> None:
    """Copy each camera's raw frames in its window from a recorded session into folder."""
    recorder = SessionRecorder(folder)
    for message in clip_messages(replay(session), window_by_camera):
        recorder.write(message)
    recorder.close({"source_session": session.name})
