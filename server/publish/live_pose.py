"""Draw the detected player's skeleton on the live camera picture used for inference."""

from lib.config import load_judge_config


def pose_overlay():
    """(image, screen picture) -> the picture with the player's skeleton; loads RTMPose."""
    from rtmlib import draw_skeleton

    from server.detect.rtmpose_model import RtmPoseModel

    settings = load_judge_config()
    model = RtmPoseModel(settings.pose)  # the GPU where there is one: half the CPU time

    def estimate(picture):
        """The player's points and scores, moving to the CPU if this GPU cannot predict."""
        nonlocal model
        try:
            return model.estimate(picture)
        except Exception:  # CoreML can advertise support on Macs where prediction fails
            model = RtmPoseModel(settings.pose, device="cpu")
            return model.estimate(picture)

    def draw(image, picture):
        """`picture`, with the skeleton where the model finds the player."""
        found = estimate(picture)
        if found is None:
            return picture
        points, scores = found
        return draw_skeleton(
            picture, points[None], scores[None], kpt_thr=settings.skeleton.min_joint_confidence
        )

    return draw
