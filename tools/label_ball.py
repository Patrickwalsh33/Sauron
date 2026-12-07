"""Ball labeller (#31): click the centre of the ball's blur streak in each frame of one camera.

    python main.py label-ball data/sessions/<session> --camera side_left --serve-id <id> \\
        --verdict FAULT --contact-height-m 1.12 --first-frame 400 --last-frame 540
    python main.py label-ball data/sessions/<session> --camera side_right --serve-id <id> \\
        --verdict FAULT --contact-height-m 1.12 --first-frame 9120 --last-frame 9260

Click the ball to label a frame and move on. Keys: n = ball not visible, d = next, a = back,
x = clear this frame, s = save, q = save and quit. Label one camera, then run again with the
other camera and the same serve id to add its labels to the same file. Each Pi numbers its own
frames and has its own clock, so give each camera its own frame range for the serve. A video
file also works in place of a session folder; its frame numbers are then the frame index.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2

from common.contracts import CameraId, Frame, FrameHeader, VerdictResult
from common.labels import (
    BallLabel,
    ServeLabel,
    load_serve_label,
    save_serve_label,
    with_camera_labels,
)
from server.ingest.ingest import Decoder, replay

LABELS_FOLDER = Path("data/labels")
WINDOW = "label ball"
MARK_COLOUR_BGR = (0, 0, 255)
TEXT_COLOUR_BGR = (0, 255, 255)
NANOSECONDS_PER_MILLISECOND = 1_000_000
LAST_FRAME_IN_ANY_CLIP = 10**9


def session_frames(
    session: Path, camera_id: CameraId, first_frame: int, last_frame: int
) -> list[Frame]:
    """Return one camera's decoded frames from a session folder, first_frame to last_frame."""
    decoder = Decoder()
    frames = []
    for message in replay(session):
        if message.header.camera_id != camera_id:
            continue
        if message.header.frame_number > last_frame:
            break
        # Earlier frames are still decoded: later P-frames refer back to them.
        frames.extend(decoder.decode(message))
    frames.extend(decoder.flush())
    return [frame for frame in frames if first_frame <= frame.header.frame_number <= last_frame]


def video_frames(
    video: Path, camera_id: CameraId, first_frame: int, last_frame: int
) -> list[Frame]:
    """Return a plain video file's frames, numbered by index and timed from the video start."""
    capture = cv2.VideoCapture(str(video))
    frames = []
    frame_number = 0
    has_frame, image = capture.read()
    while has_frame and frame_number <= last_frame:
        if frame_number >= first_frame:
            time_ns = round(capture.get(cv2.CAP_PROP_POS_MSEC) * NANOSECONDS_PER_MILLISECOND)
            header = FrameHeader(camera_id, frame_number, time_ns, 0, 0)
            frames.append(Frame(header=header, image=image))
        frame_number += 1
        has_frame, image = capture.read()
    return frames


def draw_frame(frame: Frame, labels_by_frame: dict[int, BallLabel], frame_count: int) -> None:
    """Show the frame with its mark (if labelled) and a status line."""
    shown = frame.image.copy()
    label = labels_by_frame.get(frame.header.frame_number)
    if label is None:
        status = "not labelled"
    elif label.uv is None:
        status = "no ball"
    else:
        status = f"ball ({label.uv[0]:.0f}, {label.uv[1]:.0f})"
        centre = (round(label.uv[0]), round(label.uv[1]))
        cv2.drawMarker(shown, centre, MARK_COLOUR_BGR, cv2.MARKER_CROSS, 24, 1)
    line = (
        f"{frame.header.camera_id} frame {frame.header.frame_number} | "
        f"{len(labels_by_frame)}/{frame_count} labelled | {status}"
    )
    cv2.putText(shown, line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOUR_BGR, 2)
    cv2.imshow(WINDOW, shown)


def label_frames(frames: list[Frame], labels_by_frame: dict[int, BallLabel], save) -> None:
    """Run the click-and-key loop until q, editing labels_by_frame and calling save on s or q."""
    index = 0
    clicked = None

    def on_mouse(event, u, v, flags, parameter):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked = (float(u), float(v))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        header = frames[index].header
        draw_frame(frames[index], labels_by_frame, len(frames))
        key = chr(cv2.waitKey(30) & 0xFF)
        if clicked is not None or key == "n":
            uv = clicked if key != "n" else None
            labels_by_frame[header.frame_number] = BallLabel(
                header.camera_id, header.frame_number, header.sensor_timestamp_ns, uv
            )
            clicked = None
            key = "d"
        if key == "x":
            labels_by_frame.pop(header.frame_number, None)
        if key in "sq":
            save()
        if key == "q":
            break
        step = {"d": 1, "a": -1}.get(key, 0)
        index = min(max(index + step, 0), len(frames) - 1)
    cv2.destroyAllWindows()


def frames_to_label(arguments: argparse.Namespace) -> list[Frame]:
    """Return the frames in the requested range, from a session folder or a video file."""
    read_frames = session_frames if arguments.recording.is_dir() else video_frames
    return read_frames(
        arguments.recording, arguments.camera, arguments.first_frame, arguments.last_frame
    )


def parse_arguments() -> argparse.Namespace:
    """Return the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path, help="session folder or video file")
    parser.add_argument("--camera", type=CameraId, required=True, choices=list(CameraId))
    parser.add_argument("--serve-id", required=True)
    parser.add_argument("--verdict", type=VerdictResult, required=True, choices=list(VerdictResult))
    parser.add_argument("--contact-height-m", type=float, default=None)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int, default=LAST_FRAME_IN_ANY_CLIP)
    return parser.parse_args()


def main() -> None:
    """Load any earlier labels and the frames, then label one camera and save."""
    arguments = parse_arguments()
    path = LABELS_FOLDER / f"{arguments.serve_id}.json"
    session = arguments.recording.stem
    serve_label = ServeLabel(arguments.serve_id, session, arguments.verdict, None, [])
    if path.exists():
        serve_label = load_serve_label(path)
    serve_label = replace(
        serve_label, verdict=arguments.verdict, contact_height_m=arguments.contact_height_m
    )
    frames = frames_to_label(arguments)
    if not frames:
        raise SystemExit(f"No {arguments.camera} frames in that range of {arguments.recording}")
    labels_by_frame = {
        label.frame_number: label
        for label in serve_label.ball_labels
        if label.camera_id == arguments.camera
    }

    def save():
        LABELS_FOLDER.mkdir(parents=True, exist_ok=True)
        labels = labels_by_frame.values()
        save_serve_label(with_camera_labels(serve_label, arguments.camera, labels), path)
        print(f"saved {len(labels_by_frame)} {arguments.camera} labels to {path}")

    label_frames(frames, labels_by_frame, save)
