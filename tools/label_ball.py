"""Ball labeller (#31): click the centre of the ball's blur streak in each frame of one camera.

    python main.py label-ball data/sessions/<session> --camera side_left --serve-id <id> \\
        --verdict FAULT --contact-height-m 1.12 --first-frame 400 --last-frame 540

Click the ball to label a frame and move on. Keys: n = ball not visible, d = next, a = back,
x = clear this frame, s = save, q = save and quit. Run it again with the other camera and the
same serve id to add that camera's labels to the same file. A video file also works in place
of a session folder; its frame numbers are then the frame index.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from common.contracts import CameraId, VerdictResult
from common.labels import ServeLabel, load_serve_label, save_serve_label, with_camera_labels
from server.ingest.ingest import Decoder, replay

LABELS_FOLDER = Path("data/labels")
WINDOW = "label ball"
MARK_COLOUR_BGR = (0, 0, 255)
TEXT_COLOUR_BGR = (0, 255, 255)


def session_frames(
    session: Path, camera_id: CameraId, first_frame: int, last_frame: int
) -> list[tuple[int, np.ndarray]]:
    """Return (frame_number, image) for one camera's recorded frames in the given range."""
    decoder = Decoder()
    frames = []
    for message in replay(session):
        if message.header.camera_id != camera_id:
            continue
        if message.header.frame_number > last_frame:
            break
        # Earlier frames are still decoded: later P-frames refer back to them.
        for frame in decoder.decode(message):
            if frame.header.frame_number >= first_frame:
                frames.append((frame.header.frame_number, frame.image))
    frames.extend(
        (frame.header.frame_number, frame.image)
        for frame in decoder.flush()
        if first_frame <= frame.header.frame_number <= last_frame
    )
    return frames


def video_frames(video: Path, first_frame: int, last_frame: int) -> list[tuple[int, np.ndarray]]:
    """Return (frame index, image) for a plain video file's frames in the given range."""
    capture = cv2.VideoCapture(str(video))
    frames = []
    frame_number = 0
    has_frame, image = capture.read()
    while has_frame and frame_number <= last_frame:
        if frame_number >= first_frame:
            frames.append((frame_number, image))
        frame_number += 1
        has_frame, image = capture.read()
    return frames


def draw_frame(image: np.ndarray, frame_number: int, uv_by_frame: dict, frame_count: int) -> None:
    """Show the frame with its mark (if labelled) and a status line."""
    shown = image.copy()
    if frame_number in uv_by_frame:
        uv = uv_by_frame[frame_number]
        status = "no ball" if uv is None else f"ball ({uv[0]:.0f}, {uv[1]:.0f})"
        if uv is not None:
            centre = (round(uv[0]), round(uv[1]))
            cv2.drawMarker(shown, centre, MARK_COLOUR_BGR, cv2.MARKER_CROSS, 24, 1)
    else:
        status = "not labelled"
    line = f"frame {frame_number} | {len(uv_by_frame)}/{frame_count} labelled | {status}"
    cv2.putText(shown, line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOUR_BGR, 2)
    cv2.imshow(WINDOW, shown)


def label_frames(frames: list[tuple[int, np.ndarray]], uv_by_frame: dict, save) -> None:
    """Run the click-and-key loop until q, editing uv_by_frame and calling save on s or q."""
    index = 0
    clicked = None

    def on_mouse(event, u, v, flags, parameter):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked = (float(u), float(v))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        frame_number, image = frames[index]
        draw_frame(image, frame_number, uv_by_frame, len(frames))
        key = chr(cv2.waitKey(30) & 0xFF)
        if clicked is not None:
            uv_by_frame[frame_number] = clicked
            clicked = None
            key = "d"
        if key == "n":
            uv_by_frame[frame_number] = None
            key = "d"
        if key == "x":
            uv_by_frame.pop(frame_number, None)
        if key in "sq":
            save()
        if key == "q":
            break
        step = {"d": 1, "a": -1}.get(key, 0)
        index = min(max(index + step, 0), len(frames) - 1)
    cv2.destroyAllWindows()


def recording_frames(arguments: argparse.Namespace) -> list[tuple[int, np.ndarray]]:
    """Return the frames to label from a session folder or a video file."""
    if arguments.recording.is_dir():
        return session_frames(
            arguments.recording, arguments.camera, arguments.first_frame, arguments.last_frame
        )
    return video_frames(arguments.recording, arguments.first_frame, arguments.last_frame)


def parse_arguments() -> argparse.Namespace:
    """Return the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path, help="session folder or video file")
    parser.add_argument("--camera", type=CameraId, required=True, choices=list(CameraId))
    parser.add_argument("--serve-id", required=True)
    parser.add_argument("--verdict", type=VerdictResult, required=True, choices=list(VerdictResult))
    parser.add_argument("--contact-height-m", type=float, default=None)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=10**9)
    return parser.parse_args()


def main() -> None:
    """Load the frames and any earlier labels, then label one camera and save."""
    arguments = parse_arguments()
    path = LABELS_FOLDER / f"{arguments.serve_id}.json"
    session = arguments.recording.stem
    serve_label = ServeLabel(arguments.serve_id, session, arguments.verdict, None, [])
    if path.exists():
        serve_label = load_serve_label(path)
    serve_label = replace(
        serve_label, verdict=arguments.verdict, contact_height_m=arguments.contact_height_m
    )
    frames = recording_frames(arguments)
    if not frames:
        raise SystemExit(f"No {arguments.camera} frames in that range of {arguments.recording}")
    uv_by_frame = serve_label.ball_labels_for(arguments.camera)

    def save():
        LABELS_FOLDER.mkdir(parents=True, exist_ok=True)
        save_serve_label(with_camera_labels(serve_label, arguments.camera, uv_by_frame), path)
        print(f"saved {len(uv_by_frame)} {arguments.camera} labels to {path}")

    label_frames(frames, uv_by_frame, save)
