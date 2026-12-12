"""Draw the detected player's skeleton on the live camera picture used for inference."""

import functools
import threading

from lib.config import JudgeConfig, load_judge_config


class CameraPose:
    """One camera's RTMPose, shared by every screen watching that camera."""

    def __init__(self, settings: JudgeConfig):
        from server.detect.rtmpose_model import RtmPoseModel  # onnxruntime is optional

        self.settings = settings
        self.model = RtmPoseModel(settings.pose)  # the GPU where there is one: half the CPU time
        self.lock = threading.Lock()  # the model reuses its last person boxes: one at a time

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

    latest = {"found": None, "busy": False}  # the last skeleton found, and a model run going
    lock = threading.Lock()

    def estimate(picture):
        found = pose.estimate(picture)
        with lock:
            latest["found"], latest["busy"] = found, False

    def draw(image, picture):
        """`picture`, with the skeleton the model found most recently.

        The model (~0.2-0.3 s) runs beside the picture, never in front of it: the live picture
        keeps the camera's frame rate and the skeleton follows one model run behind.
        """
        with lock:
            start, found = not latest["busy"], latest["found"]
            latest["busy"] = True
        if start:
            threading.Thread(target=estimate, args=(picture.copy(),), daemon=True).start()
        if found is None:
            return picture
        points, scores = found
        return draw_skeleton(picture, points[None], scores[None], kpt_thr=min_joint_confidence)

    return draw
