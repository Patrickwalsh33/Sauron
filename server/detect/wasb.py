"""Stage 4 ball, WASB: a network that looks at 3 frames in a row and marks the ball in each.

The fine-tuned network blurs the 3 together, so it marks the first frame up to a frame's travel
ahead of the ball and the last one behind it. The judge slides the 3 frames on one at a time and
keeps only the middle mark, true on every frame at 3 times the cost; live keeps all 3 marks.
Live runs on Apple's Neural Engine where there is one (NeuralEngineWasb), leaving the GPU free.

Each frame is scaled (aspect kept, padded) to 512x288, the network gives one heatmap per frame,
and each blob above the score threshold is a mark at its weighted centre. The ball is the strongest
mark or, with has_ball_checks, the yellow one on the ball's path (ball_path.py).
"""

import collections

import cv2
import numpy as np
import onnxruntime
import torch

from lib.config import CONFIG_DIR
from lib.contracts import BallDetection2D, CameraId, Frame
from server.detect.ball_path import BallPath, Mark, is_yellow
from server.detect.still_spots import StillSpots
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


def ball_blobs(heatmap: np.ndarray, min_score: float) -> list[tuple[float, float, float]]:
    """Return (u, v, peak score) of every blob above min_score in heatmap pixels, strongest
    (largest summed score) first."""
    is_ball = (heatmap > min_score).astype(np.uint8)
    count, labels = cv2.connectedComponents(is_ball)
    blobs = []
    for label in range(1, count):
        rows, columns = np.nonzero(labels == label)
        weights = heatmap[rows, columns]
        u = float(np.sum(columns * weights) / weights.sum())
        v = float(np.sum(rows * weights) / weights.sum())
        blobs.append((weights.sum(), u, v, float(weights.max())))
    return [(u, v, peak) for _, u, v, peak in sorted(blobs, reverse=True)]


def to_image_uv(uv: tuple[float, float], transform: np.ndarray) -> tuple[float, float]:
    """Return a network-input pixel as a camera-image pixel."""
    inverse = cv2.invertAffineTransform(transform)
    u, v = inverse @ np.array([uv[0], uv[1], 1.0])
    return float(u), float(v)


def marks_from_heatmap(
    frame: Frame, heatmap, transform, min_score, still_spots: StillSpots
) -> list[Mark]:
    """Return the blobs that are not spots that never move, strongest first."""
    blobs = ball_blobs(heatmap, min_score)
    moving = still_spots.moving_spots(frame.header.camera_id, [(u, v) for u, v, _ in blobs])
    return [Mark(to_image_uv((u, v), transform), peak) for u, v, peak in blobs if (u, v) in moving]


def detection_of(frame: Frame, mark: Mark | None) -> BallDetection2D | None:
    """Return the chosen mark as the frame's ball, or None without one."""
    if mark is None:
        return None
    return BallDetection2D(
        camera_id=frame.header.camera_id,
        # The session runner converts sensor time to the shared clock.
        t_ns=frame.header.sensor_timestamp_ns,
        uv=mark.uv,
        confidence=mark.confidence,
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
        self,
        network: WasbNetwork,
        min_score: float,
        device: str,
        is_every_frame: bool = False,
        has_ball_checks: bool = False,
    ):
        self.network = network
        self.is_every_frame = is_every_frame  # slide on one frame at a time, not 3
        self.min_score = min_score
        self.device = device
        # float16 when the network was halved
        self.dtype = getattr(network, "dtype", None) or next(network.parameters()).dtype
        self.still_spots = StillSpots()
        self.has_ball_checks = has_ball_checks
        self.paths: dict[CameraId, BallPath] = collections.defaultdict(BallPath)

    def heatmaps(self, images: list[np.ndarray], transform: np.ndarray) -> np.ndarray:
        """Return the 3 ball heatmaps (0-1) for 3 consecutive images."""
        with torch.no_grad():
            inputs = network_input(images, transform).to(self.device, self.dtype)
            logits = self.network(inputs)
        return logits.sigmoid()[0].float().cpu().numpy()

    def balls(self, frames: list[Frame], marks: list[list[Mark]]) -> list[BallDetection2D | None]:
        """Return the ball in each of one camera's frames, chosen from that frame's marks."""
        if self.has_ball_checks:
            yellow = [
                [mark for mark in each if is_yellow(frame.image, mark.uv)]
                for frame, each in zip(frames, marks, strict=True)
            ]
            times_ns = [frame.header.sensor_timestamp_ns for frame in frames]
            chosen = self.paths[frames[0].header.camera_id].follow(times_ns, yellow)
        else:
            chosen = [each[0] if each else None for each in marks]
        return [detection_of(frame, mark) for frame, mark in zip(frames, chosen, strict=True)]

    def detect_camera(self, frames: list[Frame]) -> list[BallDetection2D | None]:
        """Return the ball in each of one camera's frames, in order."""
        height_px, width_px = frames[0].image.shape[:2]
        transform = input_transform(width_px, height_px)
        marks: list[list[Mark]] = [[] for _ in frames]
        if self.is_every_frame:  # judging: each frame centred in its own 3, the most accurate
            if len(frames) < FRAMES_IN:
                return [None] * len(frames)
            for start in range(len(frames) - 2):
                group = frames[start : start + FRAMES_IN]
                heatmap = self.heatmaps([each.image for each in group], transform)[MIDDLE]
                marks[start + MIDDLE] = marks_from_heatmap(
                    group[MIDDLE], heatmap, transform, self.min_score, self.still_spots
                )
            # The outer two have no marks here; the judge's next piece looks at them again.
            return [None, *self.balls(frames[1:-1], marks[1:-1]), None]
        # Live: all 3 of each run. The outer two sit a few px off, but live needs the sightings:
        # with only the middle one it got ~5 a second, too few to see a drop (2026-12-13).
        for start in window_starts(len(frames)):
            group = frames[start : start + FRAMES_IN]
            heatmaps = self.heatmaps([each.image for each in group], transform)
            for offset, (frame, heatmap) in enumerate(zip(group, heatmaps, strict=True)):
                marks[start + offset] = marks_from_heatmap(
                    frame, heatmap, transform, self.min_score, self.still_spots
                )
        return self.balls(frames, marks)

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


class NeuralEngineWasb:
    """The network as a 16-bit Core ML model on Apple's Neural Engine: on an M2, 13 ms for 3
    frames against 53 ms on the GPU, heatmaps within 0.002. On the GPU, live detection on both
    cameras took all of it and Chrome stuttered drawing them (2026-12-13).

    Exported next to the weights the first time (needs the onnx package), again when they change.
    """

    dtype = torch.float16

    def __init__(self, network: WasbNetwork):
        path = FINETUNED_WEIGHTS.with_suffix(".fp16.onnx")
        if not path.exists() or path.stat().st_mtime < FINETUNED_WEIGHTS.stat().st_mtime:
            shape = (1, 3 * FRAMES_IN, INPUT_HEIGHT_PX, INPUT_WIDTH_PX)
            torch.onnx.export(
                network.half(),
                torch.zeros(shape, dtype=torch.float16),
                str(path),
                input_names=["frames"],
                output_names=["heatmaps"],
                opset_version=17,
                dynamo=False,
            )
        # 16 bit is what lets Core ML use the Neural Engine: a 32-bit model ran on the CPU.
        units = {"MLComputeUnits": "CPUAndNeuralEngine", "ModelFormat": "MLProgram"}
        providers = [("CoreMLExecutionProvider", units)]
        self.session = onnxruntime.InferenceSession(str(path), providers=providers)

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self.session.run(None, {"frames": inputs.numpy()})[0])


def has_neural_engine() -> bool:
    return "CoreMLExecutionProvider" in onnxruntime.get_available_providers()


def finetuned_detector(device: str, is_every_frame: bool = False) -> WasbBallDetector:
    """WASB with the weights fine-tuned on our clips; half precision on a GPU (2x faster).
    Only yellow marks on the ball's path count.
    device "neural_engine" runs it as NeuralEngineWasb."""
    if not FINETUNED_WEIGHTS.exists():  # data/ is not in git: each machine downloads them once
        raise FileNotFoundError(f"WASB weights not found at {FINETUNED_WEIGHTS}")
    if device == "neural_engine":
        network = NeuralEngineWasb(load_wasb_network(str(FINETUNED_WEIGHTS), "cpu"))
        return WasbBallDetector(network, MIN_SCORE, "cpu", is_every_frame, has_ball_checks=True)
    network = load_wasb_network(str(FINETUNED_WEIGHTS), device)
    if device != "cpu":  # scores move < 0.03
        network = network.half()
    return WasbBallDetector(network, MIN_SCORE, device, is_every_frame, has_ball_checks=True)
