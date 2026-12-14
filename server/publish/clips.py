"""Replay clips a browser can play: one camera's video of a judged serve as H.264 MP4.

Drawn on: the ball the judge found in each frame, as the live screen's speed-coloured trail;
the verdict and its reason; and a one-second hold on the contact frame. Real speed: the replay
page plays it slower or faster. Made on first request and kept next to serve.json.
"""

import json
import pathlib
import threading

import av
import cv2
import numpy as np

from lib.camera import CameraConfig
from lib.config import load_camera_configs
from lib.contracts import BallDetection2D, CameraId
from server.detect.live_ball import TRAIL_S, Trail, draw_ball
from server.ingest.feeds import small
from server.ingest.ingest import frames_from, replay
from server.publish.store import SERVE_FILE
from server.session_frames import shared_time_ns
from server.sync.arrival import arrival_offsets_ns

OFFSETS_FILE = "offsets_ns.json"  # each camera's clock offset the judge used, saved with the serve
CAMERA_FPS = 46
WHITE, RED, GREEN = (255, 255, 255), (60, 60, 230), (90, 200, 90)
lock = threading.Lock()  # ponytail: one clip made at a time; a second asker waits, then reuses it


def distort(camera: CameraConfig, uv) -> np.ndarray:
    """lib.camera.undistort undone: ideal pinhole pixels (N x 2) -> raw image pixels."""
    k = camera.camera_matrix
    rays = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), k, None)
    points = cv2.convertPointsToHomogeneous(rays).reshape(-1, 3)
    raw, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, camera.distortion_coefficients)
    return raw.reshape(-1, 2)


def clip_mp4(serve_folder: pathlib.Path, side: str) -> pathlib.Path:
    """The camera's replay clip of this serve as MP4, made the first time it is asked for."""
    path = serve_folder / f"clip_{side}.mp4"
    with lock:
        if not path.exists():
            make_clip(serve_folder, CameraId(f"side_{side}"), path)
    return path


def preview_mp4(serve_folder: pathlib.Path, side: str) -> pathlib.Path:
    """The camera's pictures of a serve, one video frame per picture and nothing drawn on: shown
    while it is judged, and under the judging replay's drawing after."""
    path = serve_folder / f"preview_{side}.mp4"
    with lock:
        if not path.exists():
            make_clip(serve_folder, CameraId(f"side_{side}"), path, is_pictures_only=True)
    return path


JUDGING = {"detections": [], "contact": None, "verdict": {"result": "JUDGING", "reasons": []}}


def serve_offsets_ns(serve_folder: pathlib.Path) -> dict[CameraId, int]:
    """Each camera's clock offset the judge used for this serve."""
    offsets_file = serve_folder / OFFSETS_FILE
    if offsets_file.exists():
        saved = json.loads(offsets_file.read_text())
        return {CameraId(key): value for key, value in saved.items()}
    # a serve judged before offsets were saved: estimate them again from the clip
    headers = [message.header for message in replay(serve_folder / "replay")]
    return arrival_offsets_ns(headers, sorted({each.camera_id for each in headers}))


def make_clip(
    serve_folder: pathlib.Path, camera_id: CameraId, path: pathlib.Path, is_pictures_only=False
) -> None:
    serve_file = serve_folder / SERVE_FILE
    is_judged = serve_file.exists() and not is_pictures_only
    record = json.loads(serve_file.read_text()) if is_judged else JUDGING
    recording = serve_folder / "replay"
    offsets_ns = serve_offsets_ns(serve_folder)
    camera = load_camera_configs()[camera_id]
    found = [each for each in record["detections"] if each["camera_id"] == camera_id]
    raw_uv = distort(camera, [each["uv"] for each in found]) if found else []
    sightings = [
        BallDetection2D(camera_id, each["t_ns"], tuple(uv), each["confidence"], None)
        for each, uv in zip(found, raw_uv, strict=True)
    ]
    sightings.sort(key=lambda each: each.t_ns)
    contact_ns = record["contact"]["t_ns"] if record["contact"] else None
    verdict = record["verdict"]
    words = verdict["result"].replace("_", " ")
    reasons = verdict.get("reasons") or []
    failed = [each for each in reasons if not each.startswith(("PASS", "SKIP"))]  # why it failed
    reason = failed[0].split(" ", 1)[1].split(":")[0] if failed else ""

    partial = path.with_suffix(".part.mp4")  # renamed when whole: a failed clip is not kept
    container, stream, held = None, None, False
    for frame in frames_from(recording):
        if frame.header.camera_id != camera_id:
            continue
        now_ns = shared_time_ns(frame, offsets_ns)
        picture = small(frame.image)
        recent = [each for each in sightings if now_ns - TRAIL_S * 1e9 <= each.t_ns <= now_ns]
        if recent:
            draw_ball(
                picture, Trail(tuple(recent), now_ns), picture.shape[1] / frame.image.shape[1]
            )
        is_contact = contact_ns is not None and not held and now_ns >= contact_ns
        if not is_pictures_only:
            label(picture, words, reason, "Contact" if is_contact else None)
        if container is None:  # PyAV's libx264: OpenCV has no H.264 encoder on Linux
            # faststart: the index goes first, so the browser can start playing at once
            container = av.open(str(partial), "w", options={"movflags": "+faststart"})
            stream = container.add_stream("libx264", rate=round(CAMERA_FPS))
            stream.width, stream.height = picture.shape[1], picture.shape[0]
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "veryfast"}
        video_frame = av.VideoFrame.from_ndarray(picture, format="bgr24")
        for _ in range(round(CAMERA_FPS) if is_contact else 1):  # hold contact 1 s
            container.mux(stream.encode(video_frame))
        held = held or is_contact
    if container is None:
        raise FileNotFoundError(f"no {camera_id} frames in {recording}")
    container.mux(stream.encode())  # what the encoder still holds
    container.close()
    partial.rename(path)


def label(picture, words, reason, banner):
    """The verdict along the bottom, and `banner` (if any) top centre."""
    height, width = picture.shape[:2]
    colour = GREEN if words == "LEGAL" else RED if words == "FAULT" else WHITE
    cv2.rectangle(picture, (0, height - 44), (width, height), (0, 0, 0), -1)
    text = f"{words}  {reason}" if reason else words
    cv2.putText(
        picture, text, (14, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA
    )
    if banner:
        cv2.putText(
            picture,
            banner,
            (width // 2 - 60, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (40, 240, 200),
            3,
            cv2.LINE_AA,
        )
