"""The contact: the ball in 3D at the moment the serve state machines saw the hit in the
cameras' pictures. The hit's time comes from 2D; only the height needs both cameras.

No 3D fit times the hit (2026-12-14): after the hit the ball is fast and the cameras' shutters
~10 ms apart, so its 3D points scatter, and splitting the 3D path where two gravity curves fit
best put the contact 100-250 ms off on 6 of 13 saved serves."""

from collections.abc import Mapping, Sequence

import numpy as np

from lib.config import ContactSettings
from lib.contracts import BallDetection2D, CameraId, Contact, ContactMethod
from lib.geometry import triangulate
from server.fuse.track_split import Z_AXIS


def max_miss_px(cameras: list[np.ndarray], point_m: np.ndarray, pixels: list) -> float:
    """Return how far the 3D point lands from the farther of the pixels it was triangulated from."""
    projected = [camera @ np.append(point_m, 1.0) for camera in cameras]
    misses = [
        np.hypot(*(each[:2] / each[2] - np.asarray(pixel)))
        for each, pixel in zip(projected, pixels, strict=True)
    ]
    return float(max(misses))


def pixel_at(sightings: Sequence[BallDetection2D], t_ns: int, max_gap_ns: int):
    """Return the camera's ball pixel at t_ns, between its sightings either side; None if none."""
    times = [sighting.t_ns for sighting in sightings]
    after = int(np.searchsorted(times, t_ns))
    if after == 0 or after == len(sightings):
        return None
    before_sighting, after_sighting = sightings[after - 1], sightings[after]
    if after_sighting.t_ns - before_sighting.t_ns > max_gap_ns:
        return None
    share = (t_ns - before_sighting.t_ns) / (after_sighting.t_ns - before_sighting.t_ns)
    return np.asarray(before_sighting.uv) * (1 - share) + np.asarray(after_sighting.uv) * share


FRAME_NS = 21_712_000  # one frame at 46 fps
SEEN_HIT_MAX_GAP_NS = 3 * FRAME_NS  # the ball is blurred at the hit: a frame or two may lack it
TRIANGULATION_SIGMA_M = 0.02  # the cameras' sight lines meet within ~5 cm (2026-12-13)
# One camera lost the ball at the hit: the ball's spot on the court is taken from the last frame
# both saw it, at most this long before, and may have moved at most this fast since then.
ONE_CAMERA_MAX_AGE_NS = 5 * FRAME_NS
ONE_CAMERA_MAX_DRIFT_M_PER_S = 2.0  # ponytail: a guess at the ball's sideways speed before a hit


def contact_at_seen_hit(
    detections: Sequence[BallDetection2D],
    projections: Mapping[CameraId, np.ndarray],
    t_ns: int,
    settings: ContactSettings,
) -> Contact | None:
    """Return the ball triangulated where the serve state machines put the hit, or None if a
    camera lacks it then or the two saw different things; then one_camera_contact. Its sigma is how
    far the height moves in the frame before the hit, plus the triangulation's: the ball is
    where it was a moment before, while the frame after has it flying off at speed."""
    by_camera = {camera_id: [] for camera_id in sorted(projections)}
    for detection in sorted(detections, key=lambda each: each.t_ns):
        by_camera.setdefault(detection.camera_id, []).append(detection)
    camera_ids = sorted(projections)[:2]
    cameras = [projections[camera_id] for camera_id in camera_ids]
    points = []
    for offset_ns in (-FRAME_NS, 0):
        pixels = [
            pixel_at(by_camera[camera_id], t_ns + offset_ns, SEEN_HIT_MAX_GAP_NS)
            for camera_id in camera_ids
        ]
        if any(pixel is None for pixel in pixels):
            return one_camera_contact(by_camera, projections, t_ns, settings)
        point_m = triangulate(cameras, [tuple(pixel) for pixel in pixels])
        if max_miss_px(cameras, point_m, pixels) > settings.max_pair_miss_px:
            return None  # the cameras saw two different things
        points.append(point_m)
    heights = [float(point[Z_AXIS]) for point in points]
    return Contact(
        t_ns=t_ns,
        position=points[1],
        height_m=heights[1],
        height_sigma_m=abs(heights[1] - heights[0]) + TRIANGULATION_SIGMA_M,
        method=ContactMethod.SEEN_HIT,
    )


def one_camera_contact(
    by_camera: Mapping[CameraId, Sequence[BallDetection2D]],
    projections: Mapping[CameraId, np.ndarray],
    t_ns: int,
    settings: ContactSettings,
) -> Contact | None:
    """The ball at the hit from the one camera that still sees it: where the ball is on the court
    comes from the last frame both cameras saw it (at most ONE_CAMERA_MAX_AGE_NS before), and its
    height is where this camera's sight line passes over that spot. The sigma adds how much the
    height would change were the ball ONE_CAMERA_MAX_DRIFT_M_PER_S off that spot since."""
    camera_ids = sorted(projections)[:2]
    seen = {
        camera_id: pixel_at(by_camera.get(camera_id, []), t_ns, SEEN_HIT_MAX_GAP_NS)
        for camera_id in camera_ids
    }
    seers = [camera_id for camera_id, pixel in seen.items() if pixel is not None]
    if len(seers) != 1:
        return None
    seer = seers[0]
    anchor, age_ns = None, 0
    for back in range(1, ONE_CAMERA_MAX_AGE_NS // FRAME_NS + 1):
        at_ns = t_ns - back * FRAME_NS
        pixels = [pixel_at(by_camera.get(c, []), at_ns, SEEN_HIT_MAX_GAP_NS) for c in camera_ids]
        if any(pixel is None for pixel in pixels):
            continue
        cameras = [projections[c] for c in camera_ids]
        point_m = triangulate(cameras, [tuple(pixel) for pixel in pixels])
        if max_miss_px(cameras, point_m, pixels) <= settings.max_pair_miss_px:
            anchor, age_ns = point_m, t_ns - at_ns
            break
    if anchor is None:
        return None
    heights = []
    for pixel in (pixel_at(by_camera[seer], t_ns - FRAME_NS, SEEN_HIT_MAX_GAP_NS), seen[seer]):
        if pixel is None:
            continue
        origin, direction = sight_line(projections[seer], pixel)
        along = np.dot(anchor[:2] - origin[:2], direction[:2]) / np.dot(
            direction[:2], direction[:2]
        )
        point_m = origin + along * direction
        heights.append(float(point_m[Z_AXIS]))
    slope = abs(direction[Z_AXIS]) / np.linalg.norm(direction[:2])  # height change per metre over
    drift_m = ONE_CAMERA_MAX_DRIFT_M_PER_S * age_ns / 1e9
    return Contact(
        t_ns=t_ns,
        position=point_m,
        height_m=heights[-1],
        height_sigma_m=abs(heights[-1] - heights[0]) + TRIANGULATION_SIGMA_M + drift_m * slope,
        method=ContactMethod.ONE_CAMERA,
    )


def sight_line(projection: np.ndarray, pixel) -> tuple[np.ndarray, np.ndarray]:
    """The camera's centre and the direction through `pixel`, in world metres."""
    rotation = projection[:, :3]
    origin = -np.linalg.solve(rotation, projection[:, 3])
    return origin, np.linalg.solve(rotation, np.array([pixel[0], pixel[1], 1.0]))
