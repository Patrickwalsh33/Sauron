"""RTMPose through rtmlib, as the stage 4 PoseModel (see pose-model-comparison.md)."""

import numpy as np
import onnxruntime
from rtmlib import YOLOX, Body, RTMPose

from lib.config import PoseSettings
from lib.contracts import CameraId
from server.detect.pose import most_confident_person


def fastest_onnx_device() -> str:
    """Return the fastest rtmlib device onnxruntime offers here: cuda, mps (Apple GPU) or cpu."""
    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in providers:
        return "cuda"
    if "CoreMLExecutionProvider" in providers:
        return "mps"
    return "cpu"


def no_spinning(make_session):
    """onnxruntime.InferenceSession whose worker threads sleep between runs.

    By default they busy-wait for the next run, which kept several cores busy doing nothing
    between live skeletons (2026-12-12). rtmlib builds its sessions without options, so add them.
    """

    def make(*args, **kwargs):
        options = onnxruntime.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        kwargs.setdefault("sess_options", options)
        return make_session(*args, **kwargs)

    return make


class RtmPoseModel:
    """PoseModel adapter: a small YOLOX person detector, then RTMPose-m on each person box.

    It reuses the last person boxes between frames, so each camera needs its own instance;
    use rtmpose_models_for_cameras rather than sharing one.
    """

    def __init__(self, settings: PoseSettings, device: str | None = None):
        device = device or fastest_onnx_device()
        detector_mode = Body.MODE["lightweight"]
        pose_mode = Body.MODE["balanced"]
        self.settings = settings
        make_session = onnxruntime.InferenceSession
        onnxruntime.InferenceSession = no_spinning(make_session)  # rtmlib's sessions, below
        try:
            self._load(detector_mode, pose_mode, device)
        finally:
            onnxruntime.InferenceSession = make_session
        self.person_boxes = []
        self.frames_since_detection = settings.detect_every_n_frames

    def _load(self, detector_mode, pose_mode, device):
        self.person_detector = YOLOX(
            detector_mode["det"],
            model_input_size=detector_mode["det_input_size"],
            backend="onnxruntime",
            # YOLOX crashes under CoreML (Apple GPU), so on a Mac it stays on the CPU.
            device="cpu" if device == "mps" else device,
        )
        self.pose_estimator = RTMPose(
            pose_mode["pose"],
            model_input_size=pose_mode["pose_input_size"],
            backend="onnxruntime",
            device=device,
        )

    def estimate(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the server's points and scores in this image, or None if nobody is found."""
        self._refresh_person_boxes(image)
        # RTMPose treats an empty box list as one box covering the whole image.
        if not self.person_boxes:
            return None
        people_points, people_scores = self.pose_estimator(image, bboxes=self.person_boxes)
        return most_confident_person(
            people_points, people_scores, self.settings.min_person_confidence
        )

    def _refresh_person_boxes(self, image: np.ndarray) -> None:
        if self.frames_since_detection >= self.settings.detect_every_n_frames:
            self.person_boxes = list(self.person_detector(image))
            self.frames_since_detection = 0
        self.frames_since_detection += 1


def rtmpose_models_for_cameras(
    camera_ids: list[CameraId], settings: PoseSettings, device: str | None = None
) -> dict[CameraId, RtmPoseModel]:
    """Return one RtmPoseModel per camera, so each keeps its own person boxes."""
    return {camera_id: RtmPoseModel(settings, device) for camera_id in camera_ids}
