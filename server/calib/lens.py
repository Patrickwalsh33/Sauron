"""Calibrate camera lenses from ChArUco views. See tools/calib/README.md."""

import argparse
import itertools
import pathlib
import time

import cv2
import numpy as np
import yaml

from lib.camera import planned_camera
from lib.config import CONFIG_DIR, CameraConfig, read_yaml
from lib.contracts import CameraId
from lib.serialisation import to_plain_value
from server.calib.board import detect as detect
from server.calib.board import load_settings as load_settings
from server.calib.board import make_board as make_board
from server.calib.board import print_board as print_board
from server.calib.board import with_dpi as with_dpi
from server.ingest.ingest import frames_from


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


def failures(result, cover, accept):
    """Why a calibration fails the accept limits; empty means PASS."""
    problems = []
    if result["rms_px"] > accept["max_rms_px"]:
        problems.append(f"RMS {result['rms_px']:.3f} > {accept['max_rms_px']} px")
    if cover < accept["min_coverage"]:
        problems.append(f"coverage {cover:.0%}: show the board in the corners and edges too")
    return problems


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
    planned = planned_camera(CameraId(camera_id))
    note = "PLANNED placeholder; replace via #12"
    return (planned.rotation_matrix, planned.translation_m), note


def read_yaml_comment(path):
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("# pose:"):
            return line.removeprefix("# pose:").strip()
    return "kept from the previous file"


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

    calibrate_recordings(args.recording, args.camera_id, args.out, settings)


def calibrate_recordings(recordings, camera_id, out, settings):
    board = make_board(settings["board"])
    frames = itertools.chain.from_iterable(frames_from(r) for r in recordings)
    frames = (f for f in frames if f.header.camera_id == camera_id)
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

    out = out or CONFIG_DIR / "cameras" / f"{camera_id}.yaml"
    pose, note = existing_or_planned_pose(out, camera_id)
    write_camera_yaml(out, camera_id, image_size, result, note, pose)
    print(f"wrote {out} (pose: {note})")

    problems = failures(result, cover, settings["accept"])
    print("PASS" if not problems else "FAIL: " + "; ".join(problems))
    raise SystemExit(1 if problems else 0)
