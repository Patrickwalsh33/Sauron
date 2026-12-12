"""Draw the detected player's skeleton on the live camera picture used for inference."""

import functools
import threading
import time

from lib.config import JudgeConfig, load_judge_config

SKELETONS_PER_S = 5  # live screens only (judging finds the body itself): about half the CPU


class CameraPose:
    """One camera's RTMPose, shared by every screen watching that camera."""

    def __init__(self, settings: JudgeConfig):
        from server.detect.rtmpose_model import RtmPoseModel  # onnxruntime is optional

        self.settings = settings
        self.model = RtmPoseModel(settings.pose)  # the GPU where there is one: half the CPU time
        self.lock = threading.Lock()  # the model reuses its last person boxes: one at a time
        self.found = None  # the latest skeleton, shared by every screen on this camera
        self.started_at = 0.0  # when the latest model run began
        self.state_lock = threading.Lock()

    def latest(self, picture):
        """The latest skeleton; starts a model run on `picture` beside the caller if one is due.

        At most SKELETONS_PER_S runs a second and one at a time, however many screens watch.
        """
        with self.state_lock:
            due = time.monotonic() - self.started_at >= 1 / SKELETONS_PER_S
            idle = not self.lock.locked()
            if due and idle:
                self.started_at = time.monotonic()
                threading.Thread(target=self._find, args=(picture.copy(),), daemon=True).start()
            return self.found

    def _find(self, picture):
        found = self.estimate(picture)
        with self.state_lock:
            self.found = found

    def estimate(self, picture):
        """The player's points and scores, moving to the CPU if this GPU cannot predict."""
        from server.detect.rtmpose_model import RtmPoseModel

        with self.lock:
            try:
                return self.model.estimate(picture)
            except Exception:  # CoreML can advertise support on Macs where prediction fails
                self.model = RtmPoseModel(self.settings.pose, device="cpu")
                return self.model.estimate(picture)


@functools.cache
def camera_pose(side: str) -> CameraPose:
    """`side`'s pose model, loaded the first time a screen asks for its skeleton (about 3 s)."""
    return CameraPose(load_judge_config())


def pose_overlay(side: str):
    """(image, screen picture) -> the picture with the player's skeleton."""
    from rtmlib import draw_skeleton

    pose = camera_pose(side)
    min_joint_confidence = pose.settings.skeleton.min_joint_confidence

    def draw(image, picture):
        """`picture`, with the skeleton the model found most recently.

        The model (~0.2-0.3 s) runs beside the picture, never in front of it: the live picture
        keeps the camera's frame rate and the skeleton follows one model run behind.
        """
        found = pose.latest(picture)
        if found is None:
            return picture
        points, scores = found
        return draw_skeleton(picture, points[None], scores[None], kpt_thr=min_joint_confidence)

    return draw
