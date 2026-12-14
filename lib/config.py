"""Typed loaders for config/cameras/*.yaml, config/court.yaml and config/judge.yaml.

Every tunable threshold lives in judge.yaml, so code reads it from JudgeConfig, never a literal.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml

from lib.contracts import CameraId
from lib.geometry import projection_matrix
from lib.serialisation import JsonRecord

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True, eq=False)
class CameraConfig(JsonRecord):
    """Lens and pose of one camera; the pose maps world points into camera coordinates."""

    camera_id: CameraId
    image_width_px: int
    image_height_px: int
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    rotation_matrix: np.ndarray
    translation_m: np.ndarray

    @cached_property
    def projection_matrix(self) -> np.ndarray:
        """Return P = K [R | t] for undistorted pixels."""
        return projection_matrix(self.camera_matrix, self.rotation_matrix, self.translation_m)


@dataclass(frozen=True)
class BackWall(JsonRecord):
    """One end wall: glass from the floor, then mesh above it."""

    glass_height_m: float
    mesh_height_m: float


@dataclass(frozen=True)
class GlassStep(JsonRecord):
    """One panel of the stepped side glass, measured along the side from the back wall."""

    length_m: float
    height_m: float


@dataclass(frozen=True)
class Door(JsonRecord):
    """The opening in each side's mesh, beside the net."""

    width_m: float
    height_m: float


@dataclass(frozen=True)
class CourtConfig(JsonRecord):
    """Doubles court dimensions in metres, measured in the world frame (FIP rules)."""

    width_m: float
    net_y_m: float
    service_line_distance_from_net_m: float
    line_width_m: float
    centre_line_past_service_line_m: float
    net_centre_height_m: float
    net_end_height_m: float
    back_wall: BackWall
    side_glass_steps: list[GlassStep]
    side_mesh_height_m: float
    door: Door
    panel_width_m: float
    frame_width_m: float
    wire_spacing_m: float
    net_band_m: float

    @property
    def length_m(self) -> float:
        """Return the court length: the net is halfway."""
        return 2 * self.net_y_m

    @property
    def service_line_y_m(self) -> float:
        """Return the service line's distance from the back wall."""
        return self.net_y_m - self.service_line_distance_from_net_m


@dataclass(frozen=True)
class SegmentationSettings(JsonRecord):
    """Stage 3: how serves are found in the stream and how much video to keep around each."""

    seconds_before_drop: float
    seconds_after_service_line: float
    downscale: int
    roi_height_m: float
    background_rate: float
    min_fall_frames: int
    min_fall_px: float
    min_rise_frames: int
    end_missing_frames: int
    max_serve_s: float
    merge_s: float


@dataclass(frozen=True)
class LiveServeSettings(JsonRecord):
    """Stage 3, live: how a serve after Ready is told apart from a ball lying still."""

    min_move_px: float
    min_start_sightings: int
    quiet_s: float
    max_serve_s: float
    seconds_before_hit: float  # judged from here (the drop and bounce)...
    seconds_after_hit: float  # ...to here; the serve ends this long after the hit


@dataclass(frozen=True)
class BallDetectionSettings(JsonRecord):
    """Stage 4: OpenCV colour, size and shape limits for the ball (HSV in OpenCV's 0-179 hue)."""

    hsv_lower: tuple[int, int, int]
    hsv_upper: tuple[int, int, int]
    min_diameter_px: int
    max_diameter_px: int
    min_roundness: float
    min_background_change: int


@dataclass(frozen=True)
class BallFitSettings(JsonRecord):
    """Stage 5: how far a detection may sit from the fitted curve before it is rejected."""

    max_reprojection_error_px: float


@dataclass(frozen=True)
class TrackSplitSettings(JsonRecord):
    """Stage 5: when the ball track breaks into a new segment, and when a break is a bounce."""

    min_detections_to_start_segment: int
    consecutive_misses_for_break: int
    max_bounce_height_m: float
    min_hit_speed_gain_m_per_s: float


@dataclass(frozen=True)
class PoseSettings(JsonRecord):
    """Stage 4: when a pose detection counts as a person, and how often to re-find people."""

    min_person_confidence: float
    detect_every_n_frames: int


@dataclass(frozen=True)
class SkeletonSettings(JsonRecord):
    """Stage 5: which pose keypoints to trust and how many frames to smooth each joint over."""

    min_joint_confidence: float
    smoothing_window_frames: int
    max_reprojection_error_px: float
    max_frame_gap_s: float
    waist_share_of_hip_to_shoulder: float


@dataclass(frozen=True)
class VelocityJumpSettings(JsonRecord):
    """Stage 6: the hit as the ball's velocity jumping after the bounce."""

    max_pair_gap_s: float
    max_pair_miss_px: float
    max_ball_speed_m_per_s: float
    min_fall_m: float
    min_points_each_side: int
    min_jump_m_per_s: float
    min_fit_gain: float


@dataclass(frozen=True)
class ServeMachineSettings(JsonRecord):
    """Stage 6: the serve's sequence (held, dropped, bounced, struck) in one camera's picture.
    Pixels are the camera's own; frames are counted at frames_per_s."""

    frames_per_s: float
    image_width_px: int
    image_height_px: int
    max_gap_frames: int
    max_step_px: float
    held_max_px_s: float
    held_min_frames: int
    held_wrist_px: float
    toss_margin_px: float
    held_lost_frames: int
    held_timeout_s: float
    drop_frames: int
    drop_min_px_s: float
    drop_speedup_tolerance_px_s: float
    dropped_timeout_s: float
    bounce_lost_frames: int
    bounce_min_down_px_s: float
    bounce_min_up_px_s: float
    bounce_settle_frames: int
    rebound_frames: int
    caught_min_frames: int
    caught_max_fall_px_s2: float
    bounced_timeout_s: float
    lost_frames: int
    strike_min_px_s: float
    strike_speedup: float
    strike_speed_floor_px_s: float
    strike_turn_deg: float
    strike_jump_px: float
    reversal_min_down_px_s: float
    rebounce_px: float
    rebounce_m: float
    floor_share_of_body: float
    shoulder_to_ankle_m: float
    edge_px: float
    kick_min_px_s: float
    kick_min_fit_gain: float
    kick_min_points: int
    refine_frames: int
    post_hit_s: float
    contact_agree_s: float
    height_window_s: float


@dataclass(frozen=True)
class VerdictSettings(JsonRecord):
    """Stage 7: the uncertainty band and the foot-on-ground check."""

    uncertainty_multiplier_k: float
    max_ankle_height_on_ground_m: float
    calls_foot_faults: bool  # off: only the contact height is judged


@dataclass(frozen=True)
class StorageSettings(JsonRecord):
    """Stage 8: how much video either side of the serve to keep as the replay clip."""

    replay_seconds_before_drop: float
    replay_seconds_after_service_line: float


@dataclass(frozen=True)
class JudgeConfig(JsonRecord):
    """Every tunable threshold in the pipeline, grouped by stage."""

    segmentation: SegmentationSettings
    live_serve: LiveServeSettings
    ball_detection: BallDetectionSettings
    ball_fit: BallFitSettings
    track_split: TrackSplitSettings
    pose: PoseSettings
    skeleton: SkeletonSettings
    velocity_jump: VelocityJumpSettings
    serve_machine: ServeMachineSettings
    verdict: VerdictSettings
    storage: StorageSettings


def read_yaml(path: Path) -> dict:
    """Return the parsed contents of a YAML file."""
    with open(path, encoding="utf-8") as yaml_file:
        return yaml.safe_load(yaml_file)


def load_court_config(path: Path = CONFIG_DIR / "court.yaml") -> CourtConfig:
    """Return the court dimensions from court.yaml."""
    return CourtConfig.from_dict(read_yaml(path))


def load_judge_config(path: Path = CONFIG_DIR / "judge.yaml") -> JudgeConfig:
    """Return every pipeline threshold from judge.yaml."""
    return JudgeConfig.from_dict(read_yaml(path))


def load_camera_configs(cameras_dir: Path = CONFIG_DIR / "cameras") -> dict[CameraId, CameraConfig]:
    """Return every camera in cameras_dir, keyed by id; each file must be named <camera_id>.yaml."""
    cameras = {}
    for path in sorted(cameras_dir.glob("*.yaml")):
        camera = CameraConfig.from_dict(read_yaml(path))
        if path.stem != camera.camera_id:
            raise ValueError(f"{path.name} holds camera {camera.camera_id}")
        cameras[camera.camera_id] = camera
    return cameras
