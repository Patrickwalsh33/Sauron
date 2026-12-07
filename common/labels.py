"""Hand labels for one serve clip, read by the eval runner (#38) and WASB fine-tuning (#33).

One JSON file per serve. A frame missing from ball_labels was not labelled; a frame present
with uv None was looked at and the ball is not visible in it. Each Pi numbers its own frames,
so the two cameras' labels are paired in time by sensor_timestamp_ns, not by frame_number.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from common.contracts import CameraId, VerdictResult
from common.serialisation import JsonRecord


@dataclass(frozen=True)
class BallLabel(JsonRecord):
    """The ball in one camera frame: uv is the centre of its blur streak in pixels, or None.

    sensor_timestamp_ns is the frame header's start of exposure, on the Pi clock (stage 2
    converts it to server time).
    """

    camera_id: CameraId
    frame_number: int
    sensor_timestamp_ns: int
    uv: tuple[float, float] | None


@dataclass(frozen=True)
class ServeLabel(JsonRecord):
    """One labelled serve: the true call, the measured contact height and the ball per frame.

    session is the recording folder name under data/sessions/; frame_number matches its headers.
    contact_height_m is the reference measurement, or None when it was not measured.
    """

    serve_id: str
    session: str
    verdict: VerdictResult
    contact_height_m: float | None
    ball_labels: list[BallLabel]

    def ball_labels_for(self, camera_id: CameraId) -> dict[int, tuple[float, float] | None]:
        """Return one camera's labelled frames as frame_number to ball uv (None if not visible)."""
        return {
            label.frame_number: label.uv
            for label in self.ball_labels
            if label.camera_id == camera_id
        }


def with_camera_labels(
    serve_label: ServeLabel,
    camera_id: CameraId,
    camera_labels: Iterable[BallLabel],
) -> ServeLabel:
    """Return the serve with one camera's ball labels replaced, in frame order."""
    other_cameras = [label for label in serve_label.ball_labels if label.camera_id != camera_id]
    this_camera = sorted(camera_labels, key=lambda label: label.frame_number)
    return replace(serve_label, ball_labels=other_cameras + this_camera)


def labelled_time_span_ns(serve_label: ServeLabel, camera_id: CameraId) -> tuple[int, int] | None:
    """Return the first and last labelled sensor time for one camera, or None if it has none."""
    times_ns = [
        label.sensor_timestamp_ns
        for label in serve_label.ball_labels
        if label.camera_id == camera_id
    ]
    if not times_ns:
        return None
    return min(times_ns), max(times_ns)


def save_serve_label(serve_label: ServeLabel, path: Path) -> None:
    """Write the serve's labels to path as indented JSON."""
    path.write_text(json.dumps(serve_label.as_dict(), indent=2) + "\n")


def load_serve_label(path: Path) -> ServeLabel:
    """Return the serve labels saved at path."""
    return ServeLabel.from_dict(json.loads(path.read_text()))
