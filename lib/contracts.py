"""Data contracts from architecture §6: the frame message and every pipeline type.

World coordinates are metres (see lib.geometry for the axes). Times are nanoseconds on the
server clock unless a name says otherwise.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from lib.serialisation import JsonRecord


class CameraId(StrEnum):
    SIDE_LEFT = "side_left"
    SIDE_RIGHT = "side_right"


class Joint(StrEnum):
    NOSE = "nose"
    LEFT_SHOULDER = "left_shoulder"
    RIGHT_SHOULDER = "right_shoulder"
    LEFT_ELBOW = "left_elbow"
    RIGHT_ELBOW = "right_elbow"
    LEFT_WRIST = "left_wrist"
    RIGHT_WRIST = "right_wrist"
    LEFT_HIP = "left_hip"
    RIGHT_HIP = "right_hip"
    LEFT_KNEE = "left_knee"
    RIGHT_KNEE = "right_knee"
    LEFT_ANKLE = "left_ankle"
    RIGHT_ANKLE = "right_ankle"


class SegmentKind(StrEnum):
    DROP = "drop"
    POST_BOUNCE = "post_bounce"
    OUTGOING = "outgoing"


class ContactMethod(StrEnum):
    PATH_INTERSECTION = "path_intersection"
    FRAME_WINDOW = "frame_window"
    VELOCITY_JUMP = "velocity_jump"
    SEEN_HIT = "seen_hit"  # the ball where the serve state machines saw the hit
    ONE_CAMERA = "one_camera"  # the same, from the one camera that still saw the ball


class VerdictResult(StrEnum):
    LEGAL = "LEGAL"
    FAULT = "FAULT"
    UNCERTAIN = "UNCERTAIN"
    NOT_A_SERVE = "NOT_A_SERVE"


@dataclass(frozen=True)
class FrameHeader(JsonRecord):
    """Per-frame metadata sent by a Pi; sensor_timestamp_ns is the start of exposure."""

    camera_id: CameraId
    frame_number: int
    sensor_timestamp_ns: int
    exposure_us: int
    frame_duration_us: int
    # The Pi's CLOCK_REALTIME minus CLOCK_MONOTONIC when sent. chrony keeps the Pis' realtime
    # clocks together, so sensor_timestamp_ns + clock_offset_ns is a clock both cameras share.
    clock_offset_ns: int | None = None


@dataclass(frozen=True)
class FrameMessage(JsonRecord):
    """One encoded frame from a Pi: its header plus the H.264 payload."""

    header: FrameHeader
    payload: bytes


@dataclass(frozen=True, eq=False)
class Frame:
    """Stage 1 output, stage 4 input: one decoded camera frame.

    image is H x W x 3 uint8 in BGR order (OpenCV's convention, and what RTMPose expects).
    Times stay on the Pi clock in header.sensor_timestamp_ns; stage 2 (server/sync) turns them
    into server-clock exposure midpoints (t_ns). Not a JsonRecord: images are never saved as
    JSON; the raw H.264 is recorded instead and replayed through ingest.
    """

    header: FrameHeader
    image: np.ndarray


@dataclass(frozen=True)
class BallDetection2D(JsonRecord):
    """Stage 4: the ball in one camera frame; uv is the centre of the blur streak in pixels."""

    camera_id: CameraId
    t_ns: int
    uv: tuple[float, float]
    confidence: float
    blur_vec: tuple[float, float] | None


@dataclass(frozen=True)
class Keypoints2D(JsonRecord):
    """Stage 4: body keypoints in one camera frame, each as (u, v, confidence)."""

    camera_id: CameraId
    t_ns: int
    points: dict[Joint, tuple[float, float, float]]


# Types holding numpy arrays use eq=False, since == on arrays is element-wise; compare as_dict().
@dataclass(frozen=True, eq=False)
class BallSegment3D(JsonRecord):
    """Stage 5: one ballistic flight; params holds p0 then v0 (then drag, if fitted)."""

    kind: SegmentKind
    t_start_ns: int
    t_end_ns: int
    params: np.ndarray
    covariance: np.ndarray
    residual_px: float


@dataclass(frozen=True, eq=False)
class Skeleton3D(JsonRecord):
    """Stage 5: world position of each triangulated joint at one time step."""

    t_ns: int
    joints: dict[Joint, np.ndarray]


@dataclass(frozen=True, eq=False)
class Contact(JsonRecord):
    """Stage 6: where and when the racket met the ball."""

    t_ns: int
    position: np.ndarray
    height_m: float
    height_sigma_m: float
    method: ContactMethod


@dataclass(frozen=True)
class Verdict(JsonRecord):
    """Stage 7: the call for one serve; margin_m is waist minus contact, positive is legal."""

    serve_id: str
    result: VerdictResult
    contact_height_m: float | None
    waist_height_m: float | None
    margin_m: float | None
    uncertainty_m: float | None
    foot_on_ground: bool | None
    reasons: list[str]
