"""Lens calibration with a ChArUco board (architecture §8, issue #11).

Step-by-step guide with the printable board: docs/CALIBRATION.md

1. Print the board at 100 % scale ("actual size"), then measure one square with a ruler and put
   it in config/calibration.yaml (board.square_m):
       python main.py calibrate-lens --print-board data/charuco_board.png
2. On the Pi, record while holding the board still at ~20 poses: near and far, in every corner
   and edge of the picture, tilted up to ~45° each way. Pause ~1 s at each pose.
       python -m node.capture --camera-id side_left          (60-90 s, then Ctrl-C)
3. Copy that recording (.jsonl + .h264) here and calibrate:
       python main.py calibrate-lens data/raw/side_left_<time>.jsonl --camera-id side_left
   Writes config/cameras/side_left.yaml. The lens is measured; the pose is kept if the file
   already has one, otherwise the planned pose is written as a placeholder until #12.
Then tape the focus ring: refocusing invalidates the calibration.
"""

import argparse
import itertools
import pathlib
import struct
import time
import zlib
from collections.abc import Iterator

import cv2
import numpy as np
import yaml

from common.config import CONFIG_DIR, CameraConfig, read_yaml
from common.contracts import CameraId, Frame
from common.serialisation import to_plain_value
from server.ingest.ingest import ingest, read_recording, replay


def load_settings(path=CONFIG_DIR / "calibration.yaml"):
    return read_yaml(path)


def make_board(board_cfg):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board_cfg["dictionary"]))
    return cv2.aruco.CharucoBoard(
        tuple(board_cfg["squares"]), board_cfg["square_m"], board_cfg["marker_m"], dictionary
    )


def print_board(board_cfg, path, dpi=300):
    """Write a PNG of the board at `dpi`, sized so 100 % print scale gives square_m squares."""
    board = make_board(board_cfg)
    px_per_m = dpi / 0.0254
    columns, rows = board_cfg["squares"]
    margin = int(0.01 * px_per_m)
    size = (
        round(columns * board_cfg["square_m"] * px_per_m) + 2 * margin,
        round(rows * board_cfg["square_m"] * px_per_m) + 2 * margin,
    )
    _, png = cv2.imencode(".png", board.generateImage(size, marginSize=margin))
    pathlib.Path(path).write_bytes(with_dpi(png.tobytes(), dpi))


def with_dpi(png: bytes, dpi: int) -> bytes:
    """Add a pHYs chunk so "print at actual size" uses `dpi` (OpenCV writes none: 72 dpi)."""
    px_per_m = round(dpi / 0.0254)
    data = b"pHYs" + struct.pack(">IIB", px_per_m, px_per_m, 1)
    chunk = struct.pack(">I", 9) + data + struct.pack(">I", zlib.crc32(data))
    end_of_header = 8 + 25  # signature, then the IHDR chunk
    return png[:end_of_header] + chunk + png[end_of_header:]


# ---- choosing views ----


def detect(detector, board, image):
    """(object points N x 3, image points N x 2) for the board's visible inner corners."""
    corners, ids, _, _ = detector.detectBoard(image)
    if ids is None or len(ids) < 4:
        return None
    object_points, image_points = board.matchImagePoints(corners, ids)
    return ids.ravel(), object_points.reshape(-1, 3), image_points.reshape(-1, 2)


def select_views(frames, board, selection, image_size):
    """Still, well-detected and mutually different views of the board.

    Still: the same corners moved under still_px since the previous checked frame, so there is
    no motion blur or rolling-shutter skew. Different: each view's corner bounding box differs
    from every kept one by min_view_spacing of the image, so views spread over the picture.
    """
    detector = cv2.aruco.CharucoDetector(board)
    scale = np.array(image_size * 2, dtype=float)
    views, boxes, previous = [], [], None
    for i, frame in enumerate(frames):
        if i % selection["every_nth_frame"]:
            continue
        found = detect(detector, board, frame.image)
        if found is None or len(found[0]) < selection["min_corners"]:
            previous = None
            continue
        ids, object_points, image_points = found
        still = (
            previous is not None
            and np.array_equal(previous[0], ids)
            and np.linalg.norm(previous[1] - image_points, axis=1).mean() < selection["still_px"]
        )
        previous = (ids, image_points)
        if not still:
            continue
        box = np.concatenate([image_points.min(0), image_points.max(0)]) / scale
        if boxes and min(np.abs(box - b).max() for b in boxes) < selection["min_view_spacing"]:
            continue
        boxes.append(box)
        views.append((object_points.astype(np.float32), image_points.astype(np.float32)))
        if len(views) == selection["max_views"]:
            break
    return views


def coverage(views, image_size, cells=4):
    """Share of a cells x cells grid over the image that has a corner in at least one view."""
    hit = np.zeros((cells, cells), bool)
    for _, image_points in views:
        col = np.clip((image_points[:, 0] / image_size[0] * cells).astype(int), 0, cells - 1)
        row = np.clip((image_points[:, 1] / image_size[1] * cells).astype(int), 0, cells - 1)
        hit[row, col] = True
    return float(hit.mean())


# ---- calibrating ----


def calibrate(views, image_size, outlier_factor, fix_k3=True):
    """OpenCV calibration; views with error over outlier_factor x median are dropped once."""

    def run(vs):
        obj, img = [v[0] for v in vs], [v[1] for v in vs]
        flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
        rms, k, d, rvecs, tvecs = cv2.calibrateCamera(obj, img, image_size, None, None, flags=flags)
        errors = []
        for o, p, r, t in zip(obj, img, rvecs, tvecs, strict=True):
            projected = cv2.projectPoints(o, r, t, k, d)[0].reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean(np.sum((projected - p) ** 2, axis=1)))))
        return rms, k, d.ravel(), errors

    rms, k, d, errors = run(views)
    keep = [
        v for v, e in zip(views, errors, strict=True) if e <= outlier_factor * np.median(errors)
    ]
    if len(keep) < len(views):
        rms, k, d, errors = run(keep)
    return {
        "rms_px": rms,
        "camera_matrix": k,
        "distortion": d,
        "views": len(keep),
        "dropped": len(views) - len(keep),
    }


def write_camera_yaml(path, camera_id, image_size, result, pose_note, pose):
    camera = CameraConfig(
        camera_id=CameraId(camera_id),
        image_width_px=image_size[0],
        image_height_px=image_size[1],
        camera_matrix=result["camera_matrix"],
        distortion_coefficients=result["distortion"],
        rotation_matrix=pose[0],
        translation_m=pose[1],
    )
    header = (
        f"# {camera_id}: lens from ChArUco calibration {time.strftime('%Y-%m-%d')}, "
        f"RMS {result['rms_px']:.3f} px over {result['views']} views (issue #11).\n"
        f"# pose: {pose_note}\n"
    )
    body = yaml.safe_dump(
        to_plain_value(camera.as_dict()), sort_keys=False, default_flow_style=None
    )
    pathlib.Path(path).write_text(header + body)


def existing_or_planned_pose(path, camera_id):
    """Keep a measured pose from an earlier file; otherwise the planned layout (until #12)."""
    path = pathlib.Path(path)
    if path.exists():
        old = CameraConfig.from_dict(read_yaml(path))
        note = read_yaml_comment(path)
        return (old.rotation_matrix, old.translation_m), note
    from tools.synthetic_serve import planned_camera

    planned = planned_camera(CameraId(camera_id))
    note = "PLANNED placeholder (tools/synthetic_serve.py planned_camera); replace via #12"
    return (planned.rotation_matrix, planned.translation_m), note


def read_yaml_comment(path):
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("# pose:"):
            return line.removeprefix("# pose:").strip()
    return "kept from the previous file"


# ---- command line ----


def frames_from(path) -> Iterator[Frame]:
    path = pathlib.Path(path)
    messages = read_recording(path) if path.suffix == ".jsonl" else replay(path)
    return ingest(messages)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "recording", nargs="*", type=pathlib.Path, help="<stem>.jsonl segment(s) or a session"
    )
    p.add_argument("--camera-id", choices=[c.value for c in CameraId], default="side_left")
    p.add_argument("--settings", type=pathlib.Path, default=CONFIG_DIR / "calibration.yaml")
    p.add_argument("--out", type=pathlib.Path, help="default config/cameras/<camera-id>.yaml")
    p.add_argument("--print-board", type=pathlib.Path, metavar="PNG", help="write the board")
    args = p.parse_args()
    settings = load_settings(args.settings)

    if args.print_board:
        print_board(settings["board"], args.print_board)
        print(f"wrote {args.print_board}: print at 100 % scale, then measure one square")
        return
    if not args.recording:
        p.error("give a recording, or --print-board")

    board = make_board(settings["board"])
    frames = itertools.chain.from_iterable(frames_from(r) for r in args.recording)
    frames = (f for f in frames if f.header.camera_id == args.camera_id)
    first = next(frames)
    image_size = (first.image.shape[1], first.image.shape[0])
    views = select_views(itertools.chain([first], frames), board, settings["selection"], image_size)
    print(f"{len(views)} views selected")
    if len(views) < 10:
        raise SystemExit("FAIL: fewer than 10 still views; hold the board still longer per pose")

    result = calibrate(
        views, image_size, settings["accept"]["outlier_factor"], settings["model"]["fix_k3"]
    )
    cover = coverage(views, image_size)
    k, d = result["camera_matrix"], result["distortion"]
    print(
        f"RMS {result['rms_px']:.3f} px over {result['views']} views ({result['dropped']} dropped)"
    )
    print(f"fx {k[0, 0]:.1f}  fy {k[1, 1]:.1f}  cx {k[0, 2]:.1f}  cy {k[1, 2]:.1f}")
    print(f"distortion {np.round(d, 4)}")
    print(f"coverage {cover:.0%} of the image")

    out = args.out or CONFIG_DIR / "cameras" / f"{args.camera_id}.yaml"
    pose, note = existing_or_planned_pose(out, args.camera_id)
    write_camera_yaml(out, args.camera_id, image_size, result, note, pose)
    print(f"wrote {out} (pose: {note})")

    accept = settings["accept"]
    failures = []
    if result["rms_px"] > accept["max_rms_px"]:
        failures.append(f"RMS {result['rms_px']:.3f} > {accept['max_rms_px']} px")
    if cover < accept["min_coverage"]:
        failures.append(f"coverage {cover:.0%}: show the board in the corners and edges too")
    print("PASS" if not failures else "FAIL: " + "; ".join(failures))
    raise SystemExit(1 if failures else 0)
