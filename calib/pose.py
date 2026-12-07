"""Camera pose from floor points with known positions (architecture §8, issue #12).

The lens (camera_matrix, distortion) must already be in config/cameras/<id>.yaml (#11).

1. Tape crosses on the floor, measure each in the world frame (origin centre of the back wall,
   X across, Y toward the net, Z up) and list them in config/pose_points.yaml.
2. Record a few seconds with the camera in its final position, then:
       python main.py calibrate-pose data/raw/side_right_<time>_0001.jsonl --camera-id side_right
   Click each named point when asked (s = not visible, skip). Clicks are saved to
   config/cameras/<id>.points.yaml, so a re-run solves again without clicking (--reclick to redo).
3. It prints the error per point and the camera's position, writes R and t into the camera yaml
   (lens kept) and saves an overlay image: court lines and points drawn with the new pose.
"""

import argparse
import pathlib
import time

import cv2
import numpy as np
import yaml

from common.config import CONFIG_DIR, CameraConfig, load_court_config, read_yaml
from common.contracts import CameraId
from common.serialisation import to_plain_value


def load_points(path) -> dict[str, np.ndarray]:
    """Named world points in metres: {name: [x, y, z]}."""
    return {name: np.asarray(xyz, float) for name, xyz in read_yaml(path)["points"].items()}


def project(camera: CameraConfig, world: np.ndarray) -> np.ndarray:
    """World points (N x 3) to distorted pixels (N x 2), as they appear in the raw image."""
    rvec, _ = cv2.Rodrigues(camera.rotation_matrix)
    pixels, _ = cv2.projectPoints(
        np.asarray(world, float).reshape(-1, 3),
        rvec,
        camera.translation_m.astype(float),
        camera.camera_matrix,
        camera.distortion_coefficients,
    )
    return pixels.reshape(-1, 2)


def in_view(camera: CameraConfig, world: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Which world points a pinhole camera would see (margin as a fraction of the image).

    Use this, not the distorted projection: the k1 < 0 polynomial folds points far outside the
    view back into the picture.
    """
    cam = (camera.rotation_matrix @ np.asarray(world, float).reshape(-1, 3).T).T
    cam += camera.translation_m
    front = cam[:, 2] > 0.1
    uv = (camera.camera_matrix @ (cam / np.where(front, cam[:, 2], 1.0)[:, None]).T).T[:, :2]
    w, h = camera.image_width_px, camera.image_height_px
    inside = (uv[:, 0] > -margin * w) & (uv[:, 0] < (1 + margin) * w)
    return front & inside & (uv[:, 1] > -margin * h) & (uv[:, 1] < (1 + margin) * h)


def solve_pose(camera: CameraConfig, world: dict, pixels: dict):
    """solvePnP on the points both clicked and measured. Returns (camera, {name: error_px}).

    SQPnP needs no starting guess and handles floor-only and raised points alike; LM then
    minimises the pixel error. ponytail: no RANSAC; the per-point errors show a mis-click.
    """
    names = [n for n in pixels if n in world]
    if len(names) < 4:
        raise SystemExit(f"FAIL: {len(names)} points clicked; need at least 4, 6+ is better")
    obj = np.array([world[n] for n in names])
    img = np.array([pixels[n] for n in names], float)
    k, d = camera.camera_matrix, camera.distortion_coefficients
    ok, rvec, tvec = cv2.solvePnP(obj, img, k, d, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise SystemExit("FAIL: solvePnP found no pose")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, k, d, rvec, tvec)
    posed = CameraConfig(
        camera_id=camera.camera_id,
        image_width_px=camera.image_width_px,
        image_height_px=camera.image_height_px,
        camera_matrix=camera.camera_matrix,
        distortion_coefficients=camera.distortion_coefficients,
        rotation_matrix=cv2.Rodrigues(rvec)[0],
        translation_m=tvec.reshape(3),
    )
    errors = np.linalg.norm(project(posed, obj) - img, axis=1)
    return posed, dict(zip(names, errors.tolist(), strict=True))


def camera_position(camera: CameraConfig) -> np.ndarray:
    """Camera centre in world metres: C = -R^T t."""
    return -camera.rotation_matrix.T @ camera.translation_m


def court_lines(court) -> list[np.ndarray]:
    """Floor lines of our half of the court, each as two world end points."""
    half = court.width_m / 2
    svc = court.service_line_y_m
    ends = [
        ((-half, 0), (half, 0)),  # back wall
        ((-half, 0), (-half, court.net_y_m)),  # side walls
        ((half, 0), (half, court.net_y_m)),
        ((-half, svc), (half, svc)),  # service line
        ((0, svc), (0, court.net_y_m)),  # centre service line
        ((-half, court.net_y_m), (half, court.net_y_m)),  # net
    ]
    return [np.array([[*a, 0.0], [*b, 0.0]]) for a, b in ends]


def draw_overlay(image, camera: CameraConfig, world: dict, pixels: dict, court) -> np.ndarray:
    """Court lines and measured points drawn with the pose; clicked points as circles."""
    out = image.copy()
    for a, b in court_lines(court):
        line = np.linspace(a, b, 200)  # sampled: distortion bends straight lines
        line = line[in_view(camera, line, margin=0.05)]
        if len(line) > 1:
            pts = project(camera, line).round().astype(np.int32)
            cv2.polylines(out, [pts], False, (0, 255, 255), 2)
    for name, xyz in world.items():
        if not in_view(camera, xyz)[0]:
            continue
        u, v = project(camera, xyz[None])[0].round().astype(int)
        cv2.drawMarker(out, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, name, (u + 6, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if name in pixels:
            cv2.circle(out, np.round(pixels[name]).astype(int), 8, (0, 255, 0), 2)
    return out


def click_points(image, names) -> dict[str, list[float]]:
    """Ask for each named point in a window. s = skip (not visible), q = stop."""
    clicked, last = {}, []
    cv2.namedWindow("pose", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(
        "pose", lambda e, x, y, *_: last.append([float(x), float(y)]) if e == 1 else None
    )
    for name in names:
        last.clear()
        while not last:
            view = image.copy()
            for done, (u, v) in clicked.items():
                cv2.circle(view, (int(u), int(v)), 6, (0, 255, 0), 2)
                cv2.putText(view, done, (int(u) + 6, int(v) - 6), 0, 0.6, (0, 255, 0), 2)
            cv2.putText(view, f"click {name}  (s skip, q stop)", (20, 40), 0, 1.0, (0, 0, 255), 2)
            cv2.imshow("pose", view)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("s"), ord("q")):
                break
        if key == ord("q"):
            break
        if last:
            clicked[name] = last[0]
    cv2.destroyAllWindows()
    return clicked


def write_pose(path, camera: CameraConfig, note: str):
    """Replace the pose in the camera yaml; the lens line and values stay."""
    path = pathlib.Path(path)
    lens_line = next(
        (x for x in path.read_text().splitlines() if x.startswith("#") and "lens" in x), "# lens"
    )
    body = yaml.safe_dump(
        to_plain_value(camera.as_dict()), sort_keys=False, default_flow_style=None
    )
    path.write_text(f"{lens_line}\n# pose: {note}\n{body}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recording", type=pathlib.Path, help="<stem>.jsonl segment or a session")
    p.add_argument("--camera-id", choices=[c.value for c in CameraId], default="side_left")
    p.add_argument("--points", type=pathlib.Path, default=CONFIG_DIR / "pose_points.yaml")
    p.add_argument("--frame", type=int, default=46, help="which decoded frame to use")
    p.add_argument("--reclick", action="store_true", help="ignore saved clicks, click again")
    args = p.parse_args()
    settings = read_yaml(CONFIG_DIR / "calibration.yaml")["pose"]

    from calib.lens import frames_from  # pulls in ingest/PyAV only when actually run

    cam_path = CONFIG_DIR / "cameras" / f"{args.camera_id}.yaml"
    clicks_path = cam_path.with_suffix(".points.yaml")
    camera = CameraConfig.from_dict(read_yaml(cam_path))
    world = load_points(args.points)
    frames = (f for f in frames_from(args.recording) if f.header.camera_id == args.camera_id)
    image = next(f for i, f in enumerate(frames) if i >= args.frame).image

    if clicks_path.exists() and not args.reclick:
        pixels = read_yaml(clicks_path)
        print(f"using saved clicks {clicks_path} (--reclick to redo)")
    else:
        pixels = click_points(image, list(world))
        clicks_path.write_text(yaml.safe_dump(pixels, default_flow_style=None))

    posed, errors = solve_pose(camera, world, pixels)
    for name, err in errors.items():
        print(f"{name:>12}: {err:5.2f} px")
    rms = float(np.sqrt(np.mean(np.square(list(errors.values())))))
    x, y, z = camera_position(posed)
    print(f"RMS {rms:.2f} px over {len(errors)} points")
    print(f"camera at x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m  <- check this with a tape measure")

    note = f"solvePnP {time.strftime('%Y-%m-%d')}, {len(errors)} points, RMS {rms:.2f} px (#12)"
    write_pose(cam_path, posed, note)
    overlay = cam_path.with_suffix(".overlay.png")
    cv2.imwrite(str(overlay), draw_overlay(image, posed, world, pixels, load_court_config()))
    print(f"wrote {cam_path} and {overlay}: court lines should sit on the tape")

    worst = max(errors, key=errors.get)
    if errors[worst] > settings["max_error_px"]:
        print(f"FAIL: {worst} is {errors[worst]:.1f} px off; re-measure or --reclick it")
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
