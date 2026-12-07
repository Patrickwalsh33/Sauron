"""Synthetic two-camera serve: a known 3D ball path seen by the two planned side cameras.

Lets ball fitting, contact and judging be built and tested before the camera rig exists.
Run `python -m tools.synthetic_serve out.json` to save one serve with its ground truth.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.config import CameraConfig
from common.contracts import BallDetection2D, BallSegment3D, CameraId, SegmentKind
from common.geometry import GRAVITY_M_PER_S2, project
from common.serialisation import JsonRecord

NANOSECONDS_PER_SECOND = 1_000_000_000
GRAVITY_MAGNITUDE_M_PER_S2 = -GRAVITY_M_PER_S2[2]
SERVE_START_NS = 1_000_000_000

# OV5647 at 1296 x 972 with the stock lens: about 53.5 degrees across, so f = 648 / tan(26.75).
IMAGE_WIDTH_PX = 1296
IMAGE_HEIGHT_PX = 972
FOCAL_LENGTH_PX = 1286.0

# Architecture §2: one camera per side wall, 4.3 m from the back wall, level at 1 m,
# turned 40 degrees from facing straight across the court toward the back wall.
CAMERA_DISTANCE_FROM_BACK_WALL_M = 4.3
CAMERA_HEIGHT_M = 1.0
CAMERA_TURN_TOWARD_BACK_WALL_DEG = 40.0
SIDE_WALL_X_M = {CameraId.SIDE_LEFT: -5.0, CameraId.SIDE_RIGHT: 5.0}


@dataclass(frozen=True)
class ServeScenario:
    """The true serve: where the ball is released, how it bounces and where it is hit."""

    release_position_m: tuple[float, float, float] = (1.5, 2.2, 1.0)
    release_velocity_m_per_s: tuple[float, float, float] = (0.0, 0.3, -3.0)
    # FIP ball: dropped from 2.54 m it rebounds about 1.4 m, so e = sqrt(1.4 / 2.54).
    restitution: float = 0.74
    contact_height_m: float = 0.7
    outgoing_velocity_m_per_s: tuple[float, float, float] = (-4.0, 19.0, 2.0)
    outgoing_duration_s: float = 0.25


@dataclass(frozen=True)
class CaptureSettings:
    """How the cameras sample the serve and how imperfect the detections are."""

    frame_rate_hz: float = 46.0
    second_camera_offset_frames: float = 0.5
    pixel_noise_sd_px: float = 2.0
    dropout_probability: float = 0.0
    seed: int = 0


@dataclass(frozen=True, eq=False)
class SyntheticServe(JsonRecord):
    """Detections from both cameras plus the true path they were made from."""

    detections: dict[CameraId, list[BallDetection2D]]
    segments: list[BallSegment3D]
    contact_t_ns: int
    contact_position: np.ndarray

    def true_position_at(self, t_ns: int) -> np.ndarray:
        """Return the true ball position at a time inside the serve."""
        return position_on_path(self.segments, t_ns)


def seconds_since_start(segment: BallSegment3D, t_ns: int) -> float:
    """Return the time from the start of the segment to t_ns, in seconds."""
    return (t_ns - segment.t_start_ns) / NANOSECONDS_PER_SECOND


def position_at(segment: BallSegment3D, t_ns: int) -> np.ndarray:
    """Return p(t) = p0 + v0 t + g t^2 / 2 for a ballistic segment."""
    t = seconds_since_start(segment, t_ns)
    start_position, start_velocity = segment.params[:3], segment.params[3:6]
    return start_position + start_velocity * t + 0.5 * GRAVITY_M_PER_S2 * t**2


def velocity_at(segment: BallSegment3D, t_ns: int) -> np.ndarray:
    """Return v(t) = v0 + g t for a ballistic segment."""
    return segment.params[3:6] + GRAVITY_M_PER_S2 * seconds_since_start(segment, t_ns)


def position_on_path(segments: list[BallSegment3D], t_ns: int) -> np.ndarray:
    """Return the ball position at t_ns on whichever segment covers that time."""
    for segment in segments:
        if segment.t_start_ns <= t_ns <= segment.t_end_ns:
            return position_at(segment, t_ns)
    raise ValueError(f"{t_ns} ns is outside the serve")


def true_segment(
    kind: SegmentKind, t_start_ns: int, t_end_ns: int, position: np.ndarray, velocity: np.ndarray
) -> BallSegment3D:
    """Return a segment known exactly, so its covariance and residual are zero."""
    return BallSegment3D(
        kind=kind,
        t_start_ns=t_start_ns,
        t_end_ns=t_end_ns,
        params=np.concatenate([position, velocity]),
        covariance=np.zeros((6, 6)),
        residual_px=0.0,
    )


def time_to_height_s(height_m: float, vertical_velocity_m_per_s: float, target_m: float) -> float:
    """Return how long a ball takes to fall to target_m, choosing the later (descending) time."""
    discriminant = vertical_velocity_m_per_s**2 - 2 * GRAVITY_MAGNITUDE_M_PER_S2 * (
        target_m - height_m
    )
    if discriminant < 0:
        raise ValueError(f"the ball never reaches {target_m} m")
    root = math.sqrt(discriminant)
    return (vertical_velocity_m_per_s + root) / GRAVITY_MAGNITUDE_M_PER_S2


def to_nanoseconds(seconds: float) -> int:
    """Return a duration in whole nanoseconds."""
    return round(seconds * NANOSECONDS_PER_SECOND)


def drop_segment(scenario: ServeScenario) -> BallSegment3D:
    """Return the ball's fall from the server's hand to the floor."""
    release_position = np.array(scenario.release_position_m)
    release_velocity = np.array(scenario.release_velocity_m_per_s)
    fall_seconds = time_to_height_s(release_position[2], release_velocity[2], 0.0)
    bounce_ns = SERVE_START_NS + to_nanoseconds(fall_seconds)
    return true_segment(
        SegmentKind.DROP, SERVE_START_NS, bounce_ns, release_position, release_velocity
    )


def post_bounce_segment(drop: BallSegment3D, scenario: ServeScenario) -> BallSegment3D:
    """Return the ball's flight from the bounce up and back down to the contact height."""
    rebound_velocity = velocity_at(drop, drop.t_end_ns) * [1.0, 1.0, -scenario.restitution]
    bounce_position = position_at(drop, drop.t_end_ns) * [1.0, 1.0, 0.0]
    rise_seconds = time_to_height_s(0.0, rebound_velocity[2], scenario.contact_height_m)
    contact_ns = drop.t_end_ns + to_nanoseconds(rise_seconds)
    return true_segment(
        SegmentKind.POST_BOUNCE, drop.t_end_ns, contact_ns, bounce_position, rebound_velocity
    )


def outgoing_segment(post_bounce: BallSegment3D, scenario: ServeScenario) -> BallSegment3D:
    """Return the ball's flight from the racket toward the net."""
    contact_ns = post_bounce.t_end_ns
    return true_segment(
        SegmentKind.OUTGOING,
        contact_ns,
        contact_ns + to_nanoseconds(scenario.outgoing_duration_s),
        position_at(post_bounce, contact_ns),
        np.array(scenario.outgoing_velocity_m_per_s),
    )


def true_segments(scenario: ServeScenario) -> list[BallSegment3D]:
    """Return the drop, post_bounce and outgoing segments of the scenario."""
    drop = drop_segment(scenario)
    post_bounce = post_bounce_segment(drop, scenario)
    return [drop, post_bounce, outgoing_segment(post_bounce, scenario)]


def planned_camera(camera_id: CameraId) -> CameraConfig:
    """Return a distortion-free camera at the planned side-wall pose."""
    facing_across_x = -np.sign(SIDE_WALL_X_M[camera_id])
    turn_rad = math.radians(CAMERA_TURN_TOWARD_BACK_WALL_DEG)
    forward = np.array([facing_across_x * math.cos(turn_rad), -math.sin(turn_rad), 0.0])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    down = np.cross(forward, right)
    rotation_matrix = np.vstack([right, down, forward])
    centre_m = np.array(
        [SIDE_WALL_X_M[camera_id], CAMERA_DISTANCE_FROM_BACK_WALL_M, CAMERA_HEIGHT_M]
    )
    camera_matrix = np.array(
        [
            [FOCAL_LENGTH_PX, 0.0, IMAGE_WIDTH_PX / 2],
            [0.0, FOCAL_LENGTH_PX, IMAGE_HEIGHT_PX / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    return CameraConfig(
        camera_id=camera_id,
        image_width_px=IMAGE_WIDTH_PX,
        image_height_px=IMAGE_HEIGHT_PX,
        camera_matrix=camera_matrix,
        distortion_coefficients=np.zeros(5),
        rotation_matrix=rotation_matrix,
        translation_m=-rotation_matrix @ centre_m,
    )


def planned_cameras() -> dict[CameraId, CameraConfig]:
    """Return both planned side cameras, keyed by id."""
    return {camera_id: planned_camera(camera_id) for camera_id in CameraId}


def frame_times_ns(
    start_ns: int, end_ns: int, settings: CaptureSettings, offset_frames: float
) -> list[int]:
    """Return the exposure midpoints of every frame between start_ns and end_ns."""
    frame_period_ns = NANOSECONDS_PER_SECOND / settings.frame_rate_hz
    frame_count = math.floor((end_ns - start_ns) / frame_period_ns - offset_frames) + 1
    return [round(start_ns + (i + offset_frames) * frame_period_ns) for i in range(frame_count)]


def is_inside_image(camera: CameraConfig, pixel: tuple[float, float]) -> bool:
    """Return whether a pixel falls inside the camera's image."""
    u, v = pixel
    return 0 <= u < camera.image_width_px and 0 <= v < camera.image_height_px


def camera_detections(
    segments: list[BallSegment3D],
    camera: CameraConfig,
    offset_frames: float,
    settings: CaptureSettings,
    random_generator: np.random.Generator,
) -> list[BallDetection2D]:
    """Return one noisy detection per frame where the camera sees the ball and none is dropped."""
    detections = []
    for t_ns in frame_times_ns(
        segments[0].t_start_ns, segments[-1].t_end_ns, settings, offset_frames
    ):
        true_pixel = project(camera.projection_matrix, position_on_path(segments, t_ns))
        noise_px = random_generator.normal(0.0, settings.pixel_noise_sd_px, size=2)
        is_dropped = random_generator.random() < settings.dropout_probability
        if is_inside_image(camera, true_pixel) and not is_dropped:
            noisy_pixel = (true_pixel[0] + float(noise_px[0]), true_pixel[1] + float(noise_px[1]))
            detections.append(BallDetection2D(camera.camera_id, t_ns, noisy_pixel, 1.0, None))
    return detections


def make_synthetic_serve(scenario: ServeScenario, settings: CaptureSettings) -> SyntheticServe:
    """Return the scenario's true path and what both planned cameras would detect."""
    segments = true_segments(scenario)
    contact_ns = segments[1].t_end_ns
    random_generator = np.random.default_rng(settings.seed)
    offsets_frames = {
        CameraId.SIDE_LEFT: 0.0,
        CameraId.SIDE_RIGHT: settings.second_camera_offset_frames,
    }
    detections = {
        camera_id: camera_detections(
            segments, camera, offsets_frames[camera_id], settings, random_generator
        )
        for camera_id, camera in planned_cameras().items()
    }
    return SyntheticServe(
        detections=detections,
        segments=segments,
        contact_t_ns=contact_ns,
        contact_position=position_at(segments[1], contact_ns),
    )


def main() -> None:
    """Save one default synthetic serve, with its ground truth, as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    serve = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=arguments.seed))
    arguments.output_path.write_text(json.dumps(serve.as_dict(), indent=2))


if __name__ == "__main__":
    main()
