"""The ball on the live camera pictures: WASB on each camera's last 3 frames, marked on screen.

Needs torch: pip install -e ".[ball]".
"""

import cv2

from lib.config import CONFIG_DIR
from lib.contracts import BallDetection2D
from server.detect.live import LiveDetector
from server.ingest.feeds import CameraFeeds

WEIGHTS = CONFIG_DIR.parent / "data" / "models" / "wasb_finetuned_kitchen.pth.tar"
MIN_SCORE = 0.9  # heatmap peak below this is not a ball; the fine-tuned model is cleanest here
YELLOW = (40, 240, 200)  # BGR
MARK_RADIUS_PX = 16


def draw_ball(picture, ball: BallDetection2D, scale):
    """A ring round the ball and its score, on a picture `scale` times the frame's size."""
    centre = (round(ball.uv[0] * scale), round(ball.uv[1] * scale))
    cv2.circle(picture, centre, MARK_RADIUS_PX, YELLOW, 2, cv2.LINE_AA)
    label = (centre[0] + MARK_RADIUS_PX + 4, centre[1] + 6)
    cv2.putText(picture, f"{ball.confidence:.2f}", label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)


def start(feeds: CameraFeeds) -> LiveDetector:
    """WASB watching every camera, one network per camera thread."""
    # torch is an optional extra, so it loads only when a screen asks for the ball.
    from server.detect.wasb import WasbBallDetector, fastest_torch_device, load_wasb_network
    from server.detect.wasb_network import FRAMES_IN

    if not WEIGHTS.exists():  # data/ is not in git: each machine downloads the weights once
        raise FileNotFoundError(
            f"WASB weights not found at {WEIGHTS} (WASB fine-tuned on our labelled clip)"
        )
    device = fastest_torch_device()

    def make_finder(side):
        """This camera's WASB: frames -> the ball in the newest one, or None."""
        network = load_wasb_network(str(WEIGHTS), device)
        if device != "cpu":  # half precision: twice as fast on the GPU, scores move < 0.03
            network = network.half()
        detector = WasbBallDetector(network, MIN_SCORE, device)
        return lambda frames: detector.detect(frames)[-1]  # the ball in the newest frame

    return LiveDetector(feeds, make_finder, draw_ball, frames_in=FRAMES_IN)
