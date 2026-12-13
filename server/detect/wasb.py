"""Stage 4 ball, WASB: a network that looks at 3 frames in a row and marks the ball in each.

Only the middle frame's mark is kept: the fine-tuned network blurs the 3 together, so it marks
the first frame up to a frame's travel ahead of the ball and the last one behind it. Live, that
is one true sighting every 3rd frame (65 ms at 46 fps); the judge slides the 3 frames on one at a
time instead, for a true sighting on every frame at 3 times the cost.

Each frame is scaled (aspect kept, padded) to 512x288, the network gives one heatmap per frame,
and the ball is the weighted centre of the strongest blob above the score threshold.
"""

import collections

import cv2
import numpy as np
import torch

from lib.config import CONFIG_DIR
from lib.contracts import BallDetection2D, CameraId, Frame
from server.detect.wasb_network import FRAMES_IN, WasbNetwork

FINETUNED_WEIGHTS = CONFIG_DIR.parent / "data" / "models" / "wasb_finetuned.pth.tar"
MIDDLE = 1  # the one of the 3 heatmaps that marks the ball where it is
MIN_SCORE = 0.9  # heatmap peak below this is not a ball; the fine-tuned model is cleanest here
INPUT_WIDTH_PX = 512
INPUT_HEIGHT_PX = 288
IMAGENET_MEAN_RGB = np.array([0.485, 0.456, 0.406])
IMAGENET_STD_RGB = np.array([0.229, 0.224, 0.225])


def input_transform(image_width_px: int, image_height_px: int) -> np.ndarray:
    """Return the 2x3 affine taking a camera image into the network input, centred, aspect kept."""
    scale = min(INPUT_WIDTH_PX / image_width_px, INPUT_HEIGHT_PX / image_height_px)
    return np.array(
        [
            [scale, 0, INPUT_WIDTH_PX / 2 - scale * image_width_px / 2],
            [0, scale, INPUT_HEIGHT_PX / 2 - scale * image_height_px / 2],
        ],
        dtype=np.float32,
    )


def network_input(images: list[np.ndarray], transform: np.ndarray) -> torch.Tensor:
    """Return 3 BGR images as one normalised RGB tensor, 1 x 9 x 288 x 512."""
    channels = []
    for image in images:
        warped = cv2.warpAffine(image, transform, (INPUT_WIDTH_PX, INPUT_HEIGHT_PX))
        rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB) / 255.0
        channels.append(((rgb - IMAGENET_MEAN_RGB) / IMAGENET_STD_RGB).transpose(2, 0, 1))
    return torch.from_numpy(np.concatenate(channels)).float().unsqueeze(0)


def ball_in_heatmap(heatmap: np.ndarray, min_score: float):
    """Return (u, v, score) of the strongest blob above min_score in heatmap pixels, or None."""
    is_ball = (heatmap > min_score).astype(np.uint8)
    count, labels = cv2.connectedComponents(is_ball)
    if count < 2:
        return None
    blob_scores = [heatmap[labels == label].sum() for label in range(1, count)]
    best = int(np.argmax(blob_scores)) + 1
    rows, columns = np.nonzero(labels == best)
    weights = heatmap[rows, columns]
    u = float(np.sum(columns * weights) / weights.sum())
    v = float(np.sum(rows * weights) / weights.sum())
    return u, v, float(weights.max())


def to_image_uv(uv: tuple[float, float], transform: np.ndarray) -> tuple[float, float]:
    """Return a network-input pixel as a camera-image pixel."""
    inverse = cv2.invertAffineTransform(transform)
    u, v = inverse @ np.array([uv[0], uv[1], 1.0])
    return float(u), float(v)


def detection_from_heatmap(frame, heatmap, transform, min_score) -> BallDetection2D | None:
    found = ball_in_heatmap(heatmap, min_score)
    if found is None:
        return None
    u, v, confidence = found
    return BallDetection2D(
        camera_id=frame.header.camera_id,
        # The session runner converts sensor time to the shared clock.
        t_ns=frame.header.sensor_timestamp_ns,
        uv=to_image_uv((u, v), transform),
        confidence=confidence,
        blur_vec=None,
    )


def load_wasb_network(weights_path: str, device: str) -> WasbNetwork:
    """Return the network with WASB's published weights, ready to run on device."""
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    weights = {
        name.removeprefix("module."): value
        for name, value in checkpoint["model_state_dict"].items()
    }
    network = WasbNetwork()
    network.load_state_dict(weights)
    return network.to(device).eval()


def fastest_torch_device() -> str:
    """Return the best device this machine offers: CUDA, then Apple's GPU, then the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def window_starts(frame_count: int) -> list[int]:
    # The last group starts early so it is full; frames it repeats are just found again.
    starts = list(range(0, frame_count - FRAMES_IN + 1, FRAMES_IN))
    if frame_count % FRAMES_IN and frame_count >= FRAMES_IN:
        starts.append(frame_count - FRAMES_IN)
    return starts


class WasbBallDetector:
    """BallDetector using the WASB network; each camera's frames are taken 3 at a time."""

    def __init__(
        self, network: WasbNetwork, min_score: float, device: str, is_every_frame: bool = False
    ):
        self.network = network
        self.is_every_frame = is_every_frame  # slide on one frame at a time, not 3
        self.min_score = min_score
        self.device = device
        self.dtype = next(network.parameters()).dtype  # float16 when the network was halved

    def heatmaps(self, images: list[np.ndarray], transform: np.ndarray) -> np.ndarray:
        """Return the 3 ball heatmaps (0-1) for 3 consecutive images."""
        with torch.no_grad():
            inputs = network_input(images, transform).to(self.device, self.dtype)
            logits = self.network(inputs)
        return logits.sigmoid()[0].float().cpu().numpy()

    def detect_camera(self, frames: list[Frame]) -> list[BallDetection2D | None]:
        """Return the ball in each of one camera's frames, in order."""
        height_px, width_px = frames[0].image.shape[:2]
        transform = input_transform(width_px, height_px)
        detections: list[BallDetection2D | None] = [None] * len(frames)
        starts = range(len(frames) - 2) if self.is_every_frame else window_starts(len(frames))
        for start in starts:
            group = frames[start : start + FRAMES_IN]
            heatmap = self.heatmaps([each.image for each in group], transform)[MIDDLE]
            detections[start + MIDDLE] = detection_from_heatmap(
                group[MIDDLE], heatmap, transform, self.min_score
            )
        return detections

    def detect(self, frames: list[Frame]) -> list[BallDetection2D | None]:
        """Return the ball in each frame, in the order given; cameras are run separately."""
        indices_by_camera: dict[CameraId, list[int]] = collections.defaultdict(list)
        for index, frame in enumerate(frames):
            indices_by_camera[frame.header.camera_id].append(index)
        detections: list[BallDetection2D | None] = [None] * len(frames)
        for indices in indices_by_camera.values():
            found = self.detect_camera([frames[index] for index in indices])
            for index, detection in zip(indices, found, strict=True):
                detections[index] = detection
        return detections


def finetuned_detector(device: str, is_every_frame: bool = False) -> WasbBallDetector:
    """WASB with the weights fine-tuned on our clips; half precision on a GPU (2x faster)."""
    if not FINETUNED_WEIGHTS.exists():  # data/ is not in git: each machine downloads them once
        raise FileNotFoundError(f"WASB weights not found at {FINETUNED_WEIGHTS}")
    network = load_wasb_network(str(FINETUNED_WEIGHTS), device)
    if device != "cpu":  # scores move < 0.03
        network = network.half()
    return WasbBallDetector(network, MIN_SCORE, device, is_every_frame)
