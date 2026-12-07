"""Synthetic two-camera serve: a known 3D ball path seen by the two planned side cameras.

Lets ball fitting, contact and judging be built and tested before the camera rig exists.
Run `python -m tools.synthetic_serve out.json` to save one serve with its ground truth.
"""

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path

import numpy as np

from common.ballistics import NANOSECONDS_PER_SECOND, position_at, velocity_at
from common.config import CameraConfig
from common.contracts import BallDetection2D, BallSegment3D, CameraId, SegmentKind
from common.geometry import GRAVITY_M_PER_S2, project
from common.serialisation import JsonRecord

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


class Finish(StrEnum):
    HIT = "hit"
    MISSED_SWING = "missed_swing"
    CATCH_AND_THROW = "catch_and_throw"


@dataclass(frozen=True)
class ServeScenario:
    """The true serve: the release, any bounce-and-catch routine, the bounce and how it ends."""

    release_position_m: tuple[float, float, float] = (1.5, 2.2, 1.0)
    release_velocity_m_per_s: tuple[float, float, float] = (0.0, 0.3, -3.0)
    # FIP ball: dropped from 2.54 m it rebounds about 1.4 m, so e = sqrt(1.4 / 2.54).
    restitution: float = 0.74
    contact_height_m: float = 0.7
    outgoing_velocity_m_per_s: tuple[float, float, float] = (-4.0, 19.0, 2.0)
    outgoing_duration_s: float = 0.25
    finish: Finish = Finish.HIT
    pre_serve_bounce_catches: int = 0
    hold_duration_s: float = 0.5
    throw_carry_duration_s: float = 0.15


@dataclass(frozen=True)
class CaptureSettings:
    """How the cameras sample the serve and how imperfect the detections are."""

    frame_rate_hz: float = 46.0
    focal_length_px: float = FOCAL_LENGTH_PX
    second_camera_offset_frames: float = 0.5
    pixel_noise_sd_px: float = 2.0
    dropout_probability: float = 0.0
    seed: int = 0


@dataclass(frozen=True, eq=False)
class HeldPiece(JsonRecord):
    """The ball in the hand: caught at rest, then moved with a steady acceleration."""

    t_start_ns: int
    t_end_ns: int
    start_position: np.ndarray
    acceleration: np.ndarray


@dataclass(frozen=True, eq=False)
class SyntheticServe(JsonRecord):
    """Detections from both cameras plus the true path they were made from."""

    detections: dict[CameraId, list[BallDetection2D]]
    segments: list[BallSegment3D]
    held_pieces: list[HeldPiece]
    contact_t_ns: int | None
    contact_position: np.ndarray | None

    def true_position_at(self, t_ns: int) -> np.ndarray:
        """Return the true ball position at a time inside the serve."""
        return position_on_path(self.segments, self.held_pieces, t_ns)


def held_position_at(piece: HeldPiece, t_ns: int) -> np.ndarray:
    """Return where the hand holds the ball at t_ns."""
    t = (t_ns - piece.t_start_ns) / NANOSECONDS_PER_SECOND
    return piece.start_position + 0.5 * piece.acceleration * t**2


def position_on_path(
    segments: list[BallSegment3D], held_pieces: list[HeldPiece], t_ns: int
) -> np.ndarray:
    """Return the ball position at t_ns on whichever flight or held piece covers that time."""
    for segment in segments:
        if segment.t_start_ns <= t_ns <= segment.t_end_ns:
            return position_at(segment, t_ns)
    for piece in held_pieces:
        if piece.t_start_ns <= t_ns <= piece.t_end_ns:
            return held_position_at(piece, t_ns)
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


def flight_to_height(
    kind: SegmentKind, start_ns: int, position: np.ndarray, velocity: np.ndarray, height_m: float
) -> BallSegment3D:
    """Return a free flight that ends when the ball falls to height_m."""
    flight_seconds = time_to_height_s(position[2], velocity[2], height_m)
    return true_segment(
        kind, start_ns, start_ns + to_nanoseconds(flight_seconds), position, velocity
    )


def drop_bounce_and_rise(
    start_ns: int,
    position: np.ndarray,
    velocity: np.ndarray,
    scenario: ServeScenario,
    end_height_m: float,
) -> list[BallSegment3D]:
    """Return the drop to the floor and the rebound that falls back to end_height_m."""
    drop = flight_to_height(SegmentKind.DROP, start_ns, position, velocity, 0.0)
    bounce_position = position_at(drop, drop.t_end_ns) * [1.0, 1.0, 0.0]
    rebound_velocity = velocity_at(drop, drop.t_end_ns) * [1.0, 1.0, -scenario.restitution]
    post_bounce = flight_to_height(
        SegmentKind.POST_BOUNCE, drop.t_end_ns, bounce_position, rebound_velocity, end_height_m
    )
    return [drop, post_bounce]


def carry_to_position(
    start_ns: int, start_position: np.ndarray, end_position: np.ndarray, duration_s: float
) -> HeldPiece:
    """Return the hand bringing the ball from rest to end_position in duration_s."""
    acceleration = 2 * (end_position - start_position) / duration_s**2
    return HeldPiece(start_ns, start_ns + to_nanoseconds(duration_s), start_position, acceleration)


def carry_to_speed(
    start_ns: int, start_position: np.ndarray, end_velocity: np.ndarray, duration_s: float
) -> HeldPiece:
    """Return the hand speeding the ball from rest to end_velocity in duration_s, as in a throw."""
    acceleration = end_velocity / duration_s
    return HeldPiece(start_ns, start_ns + to_nanoseconds(duration_s), start_position, acceleration)


def serve_ending(
    post_bounce: BallSegment3D, scenario: ServeScenario
) -> tuple[list[BallSegment3D], list[HeldPiece]]:
    """Return what follows the last rebound: a hit, nothing (missed swing), or a catch and throw."""
    end_ns = post_bounce.t_end_ns
    end_position = position_at(post_bounce, end_ns)
    outgoing_velocity = np.array(scenario.outgoing_velocity_m_per_s)
    if scenario.finish is Finish.MISSED_SWING:
        return [], []
    if scenario.finish is Finish.HIT:
        outgoing_ns = end_ns + to_nanoseconds(scenario.outgoing_duration_s)
        return [
            true_segment(SegmentKind.OUTGOING, end_ns, outgoing_ns, end_position, outgoing_velocity)
        ], []
    carry = carry_to_speed(end_ns, end_position, outgoing_velocity, scenario.throw_carry_duration_s)
    throw_ns = carry.t_end_ns + to_nanoseconds(scenario.outgoing_duration_s)
    release_position = held_position_at(carry, carry.t_end_ns)
    throw = true_segment(
        SegmentKind.OUTGOING, carry.t_end_ns, throw_ns, release_position, outgoing_velocity
    )
    return [throw], [carry]


def true_path(scenario: ServeScenario) -> tuple[list[BallSegment3D], list[HeldPiece]]:
    """Return every true flight and held piece of the scenario, in time order."""
    segments, held_pieces = [], []
    release_position = np.array(scenario.release_position_m)
    release_velocity = np.array(scenario.release_velocity_m_per_s)
    start_ns = SERVE_START_NS
    for _ in range(scenario.pre_serve_bounce_catches):
        segments += drop_bounce_and_rise(
            start_ns, release_position, release_velocity, scenario, scenario.contact_height_m
        )
        catch_ns = segments[-1].t_end_ns
        catch_position = position_at(segments[-1], catch_ns)
        hold = carry_to_position(
            catch_ns, catch_position, release_position, scenario.hold_duration_s
        )
        held_pieces.append(hold)
        start_ns = hold.t_end_ns
    end_height_m = 0.0 if scenario.finish is Finish.MISSED_SWING else scenario.contact_height_m
    segments += drop_bounce_and_rise(
        start_ns, release_position, release_velocity, scenario, end_height_m
    )
    final_segments, final_held_pieces = serve_ending(segments[-1], scenario)
    return segments + final_segments, held_pieces + final_held_pieces


def planned_camera(camera_id: CameraId, focal_length_px: float = FOCAL_LENGTH_PX) -> CameraConfig:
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
            [focal_length_px, 0.0, IMAGE_WIDTH_PX / 2],
            [0.0, focal_length_px, IMAGE_HEIGHT_PX / 2],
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


def planned_cameras(focal_length_px: float = FOCAL_LENGTH_PX) -> dict[CameraId, CameraConfig]:
    """Return both planned side cameras, keyed by id."""
    return {camera_id: planned_camera(camera_id, focal_length_px) for camera_id in CameraId}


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
    true_position: Callable[[int], np.ndarray],
    frame_times: list[int],
    camera: CameraConfig,
    settings: CaptureSettings,
    random_generator: np.random.Generator,
) -> list[BallDetection2D]:
    """Return one noisy detection per frame where the camera sees the ball and none is dropped."""
    detections = []
    for t_ns in frame_times:
        true_pixel = project(camera.projection_matrix, true_position(t_ns))
        noise_px = random_generator.normal(0.0, settings.pixel_noise_sd_px, size=2)
        is_dropped = random_generator.random() < settings.dropout_probability
        if is_inside_image(camera, true_pixel) and not is_dropped:
            noisy_pixel = (true_pixel[0] + float(noise_px[0]), true_pixel[1] + float(noise_px[1]))
            detections.append(BallDetection2D(camera.camera_id, t_ns, noisy_pixel, 1.0, None))
    return detections


def contact_of(
    segments: list[BallSegment3D], scenario: ServeScenario
) -> tuple[int | None, np.ndarray | None]:
    """Return when and where the racket met the ball, or (None, None) if it never did."""
    if scenario.finish is not Finish.HIT:
        return None, None
    hit_post_bounce = segments[-2]
    return hit_post_bounce.t_end_ns, position_at(hit_post_bounce, hit_post_bounce.t_end_ns)


def make_synthetic_serve(scenario: ServeScenario, settings: CaptureSettings) -> SyntheticServe:
    """Return the scenario's true path and what both planned cameras would detect."""
    segments, held_pieces = true_path(scenario)
    true_position = partial(position_on_path, segments, held_pieces)
    random_generator = np.random.default_rng(settings.seed)
    offsets_frames = {
        CameraId.SIDE_LEFT: 0.0,
        CameraId.SIDE_RIGHT: settings.second_camera_offset_frames,
    }
    detections = {
        camera_id: camera_detections(
            true_position,
            frame_times_ns(
                segments[0].t_start_ns, segments[-1].t_end_ns, settings, offsets_frames[camera_id]
            ),
            camera,
            settings,
            random_generator,
        )
        for camera_id, camera in planned_cameras(settings.focal_length_px).items()
    }
    contact_ns, contact_position = contact_of(segments, scenario)
    return SyntheticServe(detections, segments, held_pieces, contact_ns, contact_position)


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
