"""What the umpire screen's replay draws over each camera's pictures: the ball the judge found,
where it measured the hit, and the server's waist on their body, in raw picture pixels, with each
picture's time so the drawing keeps step with the video. Made once per serve, then kept.
"""

import json
import pathlib
from collections.abc import Mapping, Sequence

import numpy as np

from lib.camera import CameraConfig, project
from lib.contracts import CameraId, Contact, Skeleton3D
from server.ingest.ingest import frames_from
from server.publish.clips import distort, serve_offsets_ns
from server.publish.store import ServeRecord, load_serve
from server.session_frames import shared_time_ns

VIEW_FILE = "judging.json"
WAIST_HALF_WIDTH_M = 0.45  # the waist line reaches this far either side of the hips


def frame_times_ns(folder: pathlib.Path) -> dict[CameraId, list[int]]:
    """Each camera's picture times on the shared clock, one per frame of its replay video.

    Decoded like make_clip does: a picture that won't decode is not in the video, and counting it
    would put every later frame's drawing a picture late.
    """
    offsets_ns = serve_offsets_ns(folder)
    times: dict[CameraId, list[int]] = {}
    for frame in frames_from(folder / "replay"):
        times.setdefault(frame.header.camera_id, []).append(shared_time_ns(frame, offsets_ns))
    return times


def hips_at(skeletons: Sequence[Skeleton3D], t_ns: int) -> np.ndarray | None:
    """The middle of the hips in the skeleton nearest t_ns that has them; None if none has."""
    for skeleton in sorted(skeletons, key=lambda each: abs(each.t_ns - t_ns)):
        hips = [point for joint, point in skeleton.joints.items() if joint.value.endswith("_hip")]
        if hips:
            return np.mean(hips, axis=0)
    return None


def waist_line(camera: CameraConfig, hips_m: np.ndarray, waist_m: float) -> list[list[float]]:
    """The two ends of a level line at waist height through the hips, in raw pixels."""
    ends_m = [[hips_m[0] + side * WAIST_HALF_WIDTH_M, hips_m[1], waist_m] for side in (-1, 1)]
    return project(camera, np.array(ends_m)).tolist()


def camera_view(
    camera: CameraConfig,
    camera_id: CameraId,
    record: ServeRecord,
    frame_times: list[int],
    hips_m: np.ndarray | None,
) -> dict:
    """One camera's drawing: picture times, the ball's sightings, the hit and the waist line."""
    found = sorted(
        (each for each in record.detections if each.camera_id == camera_id), key=lambda e: e.t_ns
    )
    raw_uv = distort(camera, [each.uv for each in found]).tolist() if found else []
    contact: Contact | None = record.contact
    waist_m = record.verdict.waist_height_m
    has_waist = hips_m is not None and waist_m is not None
    return {
        "frame_times_ns": frame_times,
        "sightings": [[each.t_ns, *uv] for each, uv in zip(found, raw_uv, strict=True)],
        "hit_uv": project(camera, contact.position[None])[0].tolist() if contact else None,
        "waist_line": waist_line(camera, hips_m, waist_m) if has_waist else None,
    }


def judging_view(folder: pathlib.Path, cameras: Mapping[CameraId, CameraConfig]) -> dict:
    """The serve's replay drawing: the call, the hit's time, and each camera's view."""
    record = load_serve(folder)
    verdict, contact = record.verdict, record.contact
    hips_m = hips_at(record.skeletons, contact.t_ns) if contact else None
    times = frame_times_ns(folder)
    return {
        "result": str(verdict.result),
        "contact_height_m": verdict.contact_height_m,
        "waist_height_m": verdict.waist_height_m,
        "hit_ns": contact.t_ns if contact else None,
        "cameras": {
            camera_id.value.removeprefix("side_"): camera_view(
                cameras[camera_id], camera_id, record, times.get(camera_id, []), hips_m
            )
            for camera_id in sorted(cameras)
        },
    }


def judging_view_json(folder: pathlib.Path, cameras: Mapping[CameraId, CameraConfig]) -> bytes:
    """The serve's replay drawing as JSON: made the first time it is asked for, then kept."""
    path = folder / VIEW_FILE
    if not path.exists():
        path.write_text(json.dumps(judging_view(folder, cameras)))
    return path.read_bytes()
