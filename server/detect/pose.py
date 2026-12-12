"""Stage 4 pose: turns a 2D pose model's output for one camera frame into Keypoints2D."""

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from lib.contracts import CameraId, Frame, Joint, Keypoints2D
from server.sync.sync import FrameClock

# A joint counts towards the body's row (its time, #72) from this score up.
MIN_ROW_SCORE = 0.3

# COCO-17 keypoint order, used by RTMPose body models; eyes and ears are not in the contract.
COCO_17_JOINT_INDEX: Mapping[Joint, int] = {
    Joint.NOSE: 0,
    Joint.LEFT_SHOULDER: 5,
    Joint.RIGHT_SHOULDER: 6,
    Joint.LEFT_ELBOW: 7,
    Joint.RIGHT_ELBOW: 8,
    Joint.LEFT_WRIST: 9,
    Joint.RIGHT_WRIST: 10,
    Joint.LEFT_HIP: 11,
    Joint.RIGHT_HIP: 12,
    Joint.LEFT_KNEE: 13,
    Joint.RIGHT_KNEE: 14,
    Joint.LEFT_ANKLE: 15,
    Joint.RIGHT_ANKLE: 16,
}


class PoseModel(Protocol):
    """A 2D pose model that finds the server in one image."""

    def estimate(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (pixel points K x 2, scores K) for the server, or None if nobody is found."""
        ...


def most_confident_person(
    people_points: np.ndarray, people_scores: np.ndarray, min_person_confidence: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the points and scores of the person with the highest mean score, or None.

    shortcut: assumes the most confident person is the server; revisit when the partner is in view.
    """
    if len(people_points) == 0:
        return None
    person_confidences = np.mean(people_scores, axis=1)
    best_person = int(np.argmax(person_confidences))
    # RTMPose reports a low-confidence whole-image "person" when nobody is there.
    if person_confidences[best_person] < min_person_confidence:
        return None
    return people_points[best_person], people_scores[best_person]


def keypoints_from_model_output(
    camera_id: CameraId,
    t_ns: int,
    pixel_points: np.ndarray,
    scores: np.ndarray,
    joint_index: Mapping[Joint, int],
) -> Keypoints2D:
    """Return Keypoints2D holding each contract joint read from its index in the model output."""
    points = {
        joint: (float(pixel_points[index, 0]), float(pixel_points[index, 1]), float(scores[index]))
        for joint, index in joint_index.items()
    }
    return Keypoints2D(camera_id=camera_id, t_ns=t_ns, points=points)


def estimate_keypoints(
    model: PoseModel,
    camera_id: CameraId,
    t_ns: int,
    image: np.ndarray,
    joint_index: Mapping[Joint, int] = COCO_17_JOINT_INDEX,
) -> Keypoints2D | None:
    """Return the server's keypoints in one camera frame, or None if the model finds nobody."""
    model_output = model.estimate(image)
    if model_output is None:
        return None
    pixel_points, scores = model_output
    return keypoints_from_model_output(camera_id, t_ns, pixel_points, scores, joint_index)


def body_row(
    pixel_points: np.ndarray,
    scores: np.ndarray,
    joint_index: Mapping[Joint, int] = COCO_17_JOINT_INDEX,
) -> float:
    """Return the raw image row to time the whole body by: the median row of its sure joints.

    shortcut: one time per skeleton, since Keypoints2D has a single t_ns. Head and feet of a
    full-height person are ~10 ms apart on the rolling shutter; per-joint times would need the
    contract to change.
    """
    indices = list(joint_index.values())
    rows, joint_scores = pixel_points[indices, 1], scores[indices]
    sure = rows[joint_scores >= MIN_ROW_SCORE]
    return float(np.median(sure if len(sure) else rows))


def estimate_keypoints_in_frame(
    model: PoseModel,
    frame: Frame,
    clock: FrameClock,
    joint_index: Mapping[Joint, int] = COCO_17_JOINT_INDEX,
) -> Keypoints2D | None:
    """Return the server's keypoints in one frame, timed on the server clock by the body's row."""
    model_output = model.estimate(frame.image)
    if model_output is None:
        return None
    pixel_points, scores = model_output
    t_ns = clock.time_ns(frame.header, body_row(pixel_points, scores, joint_index))
    return keypoints_from_model_output(
        frame.header.camera_id, t_ns, pixel_points, scores, joint_index
    )
