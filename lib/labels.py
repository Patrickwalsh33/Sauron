"""Hand labels for one serve clip, read by the eval runner (#38) and WASB fine-tuning (#33).

One JSON file per serve. A frame missing from ball_labels was not labelled; a frame present
with uv None was looked at and the ball is not visible in it. Each Pi numbers its own frames
and has its own clock, so the two cameras' labels are paired in time only after stage 2 (#13)
converts sensor_timestamp_ns to the server clock; frame numbers never pair them.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from lib.contracts import CameraId, VerdictResult
from lib.serialisation import JsonRecord


@dataclass(frozen=True)
class BallLabel(JsonRecord):
    """The ball in one camera frame: uv is the centre of its blur streak in pixels, or None.

    radius_px is the ball's radius when it was drawn as a circle, or None when only its centre
    was marked.

    sensor_timestamp_ns is the frame header's start of exposure on that Pi's own kernel clock;
    stage 2 converts it to server time using the recording's clock sample.
    """

    camera_id: CameraId
    frame_number: int
    sensor_timestamp_ns: int
    uv: tuple[float, float] | None
    radius_px: float | None = None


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


def save_serve_label(serve_label: ServeLabel, path: Path) -> None:
    """Write the serve's labels to path as indented JSON."""
    path.write_text(json.dumps(serve_label.as_dict(), indent=2) + "\n")


def load_serve_label(path: Path) -> ServeLabel:
    """Return the serve labels saved at path."""
    return ServeLabel.from_dict(json.loads(path.read_text()))
