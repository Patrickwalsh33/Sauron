"""Draw the detected player's skeleton on the live camera picture used for inference."""

import sys

from lib.config import load_judge_config
from server.ingest.feeds import small


def pose_overlay():
    """image -> the screen picture with the player's skeleton on it; loads RTMPose (optional)."""
    from rtmlib import draw_skeleton

    from server.detect.rtmpose_model import RtmPoseModel

    settings = load_judge_config()
    # CoreML can advertise support on Macs where prediction fails. CPU works there.
    model = RtmPoseModel(settings.pose, device="cpu" if sys.platform == "darwin" else None)

    def draw(image):
        """The screen-sized picture, with the skeleton where the model finds the player."""
        picture = small(image)
        found = model.estimate(picture)
        if found is None:
            return picture
        points, scores = found
        return draw_skeleton(
            picture, points[None], scores[None], kpt_thr=settings.skeleton.min_joint_confidence
        )

    return draw
