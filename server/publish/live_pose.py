"""Draw the detected player's skeleton on the live camera frame used for inference."""

import sys
import time

import cv2

from lib.config import load_judge_config
from server.calib.live import STREAM_FPS, STREAM_WIDTH


def pose_jpegs(calibration, side):
    """Load the optional model only when a viewer requests a skeleton stream."""
    from rtmlib import draw_skeleton

    from server.detect.rtmpose_model import RtmPoseModel

    settings = load_judge_config()
    # CoreML can advertise support on Macs where prediction fails. CPU works there.
    model = RtmPoseModel(settings.pose, device="cpu" if sys.platform == "darwin" else None)

    def frames():
        previous = None
        while True:
            frame = calibration.next_frame(side, previous, timeout=15.0)
            if frame is None:
                yield None
                continue
            previous = frame
            scale = STREAM_WIDTH / frame.image.shape[1]
            image = cv2.resize(frame.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            detection = model.estimate(image)
            if detection is not None:
                points, scores = detection
                image = draw_skeleton(
                    image,
                    points[None],
                    scores[None],
                    kpt_thr=settings.skeleton.min_joint_confidence,
                )
            yield cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            time.sleep(1 / STREAM_FPS)

    return frames()
