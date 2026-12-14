"""Fine-tune WASB on hand-labelled frames of one clip, then score it on held-out labels.

    python finetune_wasb.py <out.pth> <video> <labels.json> [<video> <labels.json> ...]
        [--start <checkpoint>] [--epochs N]

Several clips train together (e.g. a ball clip and a no-ball clip). --start continues from an
earlier fine-tune instead of the tennis weights. Every 4th labelled frame of each clip is held
out for testing. 30% of the training windows are zoomed out (shrunk, padded) so close-up balls
also teach the network far, small ones, and 30% get a small random light change (brightness,
white balance, grain) so one dark kitchen does not stand for every room; each epoch also
scores the test frames shrunk to 30%. Each label gives 3 training windows (the labelled frame
first, middle or last of 3 consecutive frames); only the labelled frame's heatmap is trained.
Images are fitted whole into 512x288 (scaled to the height, padded).
"""

import argparse
import collections
import concurrent.futures
import os
import pathlib
import time

import cv2
import numpy as np
import torch

from lib.labels import load_serve_label
from server.detect.wasb import (
    IMAGENET_MEAN_RGB,
    IMAGENET_STD_RGB,
    INPUT_HEIGHT_PX,
    INPUT_WIDTH_PX,
    ball_blobs,
    fastest_torch_device,
    load_wasb_network,
)

WEIGHTS = "wasb_tennis.pth.tar"  # the published tennis model; --start picks another
EPOCHS = 12
BATCH = 2  # the default, for an 8 GB Mac: training memory grows with the batch (--batch)
LEARNING_RATE = 1e-4
MIN_SCORES = (0.5, 0.7, 0.9)  # scored at each: a higher score cuts wrong detections
THREADS = 2  # on a laptop, leave the rest of its cores free; on a GPU box all are used
X_RADIUS_PX = 8  # an X label (centre only) is trained as a ball this big in the network input
ZOOM_SHARE = 0.3  # share of training windows zoomed out; the rest keep the close-up size
LIGHT_SHARE = 0.3  # share of training windows given a random light change
BRIGHTNESS_RANGE = (0.75, 1.4)  # court lights are brighter than the kitchen
WHITE_BALANCE_RANGE = (0.9, 1.1)  # per colour channel: warm kitchen light vs white floodlight
MAX_BALL_WEIGHT = 400.0  # cap: a zoomed-out ball's few pixels must not outweigh false alarms
GRAIN_SIGMA = 0.03  # sensor noise, in 0-1 brightness
ZOOM_RANGE = (0.2, 1.0)  # zoomed windows are shrunk to this share of their size
TEST_ZOOM = 0.3  # a 40-90 px close-up ball becomes the 12-28 px of a far one
BLACK = -IMAGENET_MEAN_RGB / IMAGENET_STD_RGB  # the padding colour, normalised


def whole_picture_transform(width_px, height_px):
    """The 2x3 affine fitting the whole picture into the network input, centred, aspect kept."""
    scale = min(INPUT_WIDTH_PX / width_px, INPUT_HEIGHT_PX / height_px)
    return np.array(
        [
            [scale, 0, INPUT_WIDTH_PX / 2 - scale * width_px / 2],
            [0, scale, INPUT_HEIGHT_PX / 2 - scale * height_px / 2],
        ],
        dtype=np.float32,
    )


def warped(image, transform):
    """One BGR camera image fitted into the network input, as 3 RGB channels (uint8: a frame
    held for training takes half the memory of float16, so ~2,800 labels fit Colab's RAM)."""
    fitted = cv2.warpAffine(image, transform, (INPUT_WIDTH_PX, INPUT_HEIGHT_PX))
    return cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)


def network_input(frames):
    """Consecutive warped frames as one normalised network input (float16, 3 channels each)."""
    mean = np.tile(IMAGENET_MEAN_RGB, len(frames))[:, None, None]
    std = np.tile(IMAGENET_STD_RGB, len(frames))[:, None, None]
    return ((np.concatenate(frames) / 255.0 - mean) / std).astype(np.float16)


def read_frames(clip, video, wanted):
    """The wanted frame numbers of the video, keyed (clip, number), warped (see network_input)."""
    capture, frames, index = cv2.VideoCapture(video), {}, 0
    ok, image = capture.read()
    transform = whole_picture_transform(image.shape[1], image.shape[0])
    while ok:
        if index in wanted:
            frames[(clip, index)] = warped(image, transform)
        index += 1
        ok, image = capture.read()
    return frames, transform


def zoom_out(window, transform, zoom, left_px, top_px):
    """The 3-frame window shrunk by zoom with its top left at (left, top), and its new transform."""
    frames = []
    for frame in np.split(window, 3):
        small = cv2.resize(
            frame.transpose(1, 2, 0).astype(np.float32),
            (round(INPUT_WIDTH_PX * zoom), round(INPUT_HEIGHT_PX * zoom)),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.empty((INPUT_HEIGHT_PX, INPUT_WIDTH_PX, 3), np.float32)
        canvas[:] = BLACK
        canvas[top_px : top_px + small.shape[0], left_px : left_px + small.shape[1]] = small
        frames.append(canvas.transpose(2, 0, 1).astype(np.float16))
    shrink = np.array([[zoom, 0, left_px], [0, zoom, top_px], [0, 0, 1]], np.float32)
    return np.concatenate(frames), (shrink @ np.vstack([transform, [0, 0, 1]]))[:2]


def random_zoom_out(window, transform, rng):
    """Half the time, the window zoomed out to a random size and place; else unchanged."""
    if rng.random() >= ZOOM_SHARE:
        return window, transform, 1.0
    zoom = rng.uniform(*ZOOM_RANGE)
    left_px = int(rng.integers(0, int(INPUT_WIDTH_PX * (1 - zoom)) + 1))
    top_px = int(rng.integers(0, int(INPUT_HEIGHT_PX * (1 - zoom)) + 1))
    return (*zoom_out(window, transform, zoom, left_px, top_px), zoom)


def centred_zoom_out(window, transform, zoom):
    """The window shrunk by zoom into the middle of the input."""
    left_px = round(INPUT_WIDTH_PX * (1 - zoom) / 2)
    top_px = round(INPUT_HEIGHT_PX * (1 - zoom) / 2)
    return zoom_out(window, transform, zoom, left_px, top_px)


def random_light(window, rng):
    """Sometimes (LIGHT_SHARE), the window under other light: one change on all 3 frames."""
    if rng.random() >= LIGHT_SHARE:
        return window
    mean, std = IMAGENET_MEAN_RGB[:, None, None], IMAGENET_STD_RGB[:, None, None]
    gain = rng.uniform(*BRIGHTNESS_RANGE) * rng.uniform(*WHITE_BALANCE_RANGE, size=(3, 1, 1))
    frames = []
    for frame in np.split(window.astype(np.float32), 3):
        rgb = frame * std + mean
        rgb = np.clip(rgb * gain + rng.normal(0, GRAIN_SIGMA, rgb.shape), 0, 1)
        frames.append(((rgb - mean) / std).astype(np.float16))
    return np.concatenate(frames)


def target_heatmap(label, transform, zoom=1.0):
    """The heatmap the network should give for this label: a filled disc on the ball, or empty."""
    heatmap = np.zeros((INPUT_HEIGHT_PX, INPUT_WIDTH_PX), np.float32)
    if label.uv is not None:
        u, v = transform @ np.array([*label.uv, 1.0])
        radius = (label.radius_px * transform[0, 0]) if label.radius_px else X_RADIUS_PX * zoom
        cv2.circle(heatmap, (round(u), round(v)), max(2, round(radius)), 1.0, -1)
    return heatmap


def windows(keys, frames):
    """((clip, first frame number), labelled position 0-2) for every full window by a label."""
    return [
        ((clip, number - position), position)
        for clip, number in keys
        for position in range(3)
        if all((clip, number - position + step) in frames for step in range(3))
    ]


def as_device_input(inputs, device):
    """A stack of network inputs on the device, channels-last on CUDA (see train)."""
    tensor = torch.from_numpy(inputs).float().to(device)
    return tensor.contiguous(memory_format=torch.channels_last) if device == "cuda" else tensor


def batch_tensors(batch, labels, frames, transform, device, rng):
    """Inputs, targets and which output channel is trained, for one batch of windows."""
    inputs, targets = [], []
    for (clip, start), position in batch:
        window = network_input([frames[(clip, start + step)] for step in range(3)])
        window, window_transform, zoom = random_zoom_out(random_light(window, rng), transform, rng)
        inputs.append(window)
        targets.append(target_heatmap(labels[(clip, start + position)], window_transform, zoom))
    inputs = as_device_input(np.stack(inputs), device)
    targets = torch.from_numpy(np.stack(targets)).to(device)
    positions = torch.tensor([position for _, position in batch], device=device)
    return inputs, targets, positions


def train(
    network,
    train_windows,
    labels,
    frames,
    transform,
    device,
    test_numbers,
    out,
    epochs,
    batch_size=BATCH,
):
    """Fine-tune on the training windows, scoring the held-out labels and saving the model after
    every epoch; a ball pixel weighs as much as all background pixels.

    On CUDA it trains in mixed precision (tensor cores only speed up float16) with channels-last
    tensors (the layout their convolutions run fastest in), and the next batches are cut and
    augmented on all but one CPU core while the GPU trains: an A100 outruns one core."""
    # ponytail: Adam's step grows with the square root of the batch, so a bigger batch's fewer
    # steps still learn as far; at BATCH it is LEARNING_RATE as before.
    learning_rate = LEARNING_RATE * (batch_size / BATCH) ** 0.5
    optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate)
    mixed = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    rng = np.random.default_rng()
    # numpy and OpenCV let go of the GIL on whole-image work, so threads cut batches in parallel
    workers = max(1, (os.cpu_count() or 2) - 1) if mixed else 1
    prepare = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    print(
        f"batch {batch_size}, learning rate {learning_rate:.1e}, mixed precision {mixed},"
        f" {workers} CPU threads cutting batches",
        flush=True,
    )
    if mixed:
        network.to(memory_format=torch.channels_last)
    network.train()
    for epoch in range(epochs):
        order, total, started = np.random.permutation(len(train_windows)), 0.0, time.time()
        batches = [
            [train_windows[index] for index in order[first : first + batch_size]]
            for first in range(0, len(order), batch_size)
        ]
        # each batch gets its own random generator: one shared by the threads is not thread-safe
        seeds = rng.integers(2**63, size=len(batches))

        def cut(number, batches=batches, seeds=seeds):
            return prepare.submit(
                batch_tensors,
                batches[number],
                labels,
                frames,
                transform,
                device,
                np.random.default_rng(seeds[number]),
            )

        # a few batches ahead per thread: each waits on the GPU, so all of them would fill it
        ahead = 2 * workers
        upcoming = collections.deque(cut(number) for number in range(min(ahead, len(batches))))
        for number, batch in enumerate(batches):
            inputs, targets, positions = upcoming.popleft().result()
            if number + ahead < len(batches):
                upcoming.append(cut(number + ahead))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed):
                logits = network(inputs)[torch.arange(len(batch), device=device), positions]
            ball_share = targets.mean().clamp(min=1e-4)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(),
                targets,
                pos_weight=((1 - ball_share) / ball_share).clamp(max=MAX_BALL_WEIGHT),
            )
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += loss.item() * len(batch)
        network.eval()
        print(
            f"epoch {epoch + 1}: loss {total / len(order):.4f} ({time.time() - started:.0f} s)",
            flush=True,
        )
        for zoom in (1.0, TEST_ZOOM):
            heatmaps = test_heatmaps(
                network, test_numbers, frames, transform, device, zoom, batch_size, mixed
            )
            for min_score in MIN_SCORES:
                hits, balls, wrong, false_alarms = score(heatmaps, labels, test_numbers, min_score)
                size = "close-up" if zoom == 1.0 else f"far ({zoom:.0%})"
                print(
                    f"  score >= {min_score} {size}: found {hits}/{balls} ({hits / balls:.0%})"
                    f" · wrong {wrong} · false alarms {false_alarms}",
                    flush=True,
                )
        torch.save({"model_state_dict": network.state_dict()}, f"{out}.epoch{epoch + 1}")
        network.train()
    network.eval()


def test_heatmaps(network, test_numbers, frames, transform, device, zoom, batch_size, mixed):
    """{(clip, number): (ball heatmap, its inverse transform)} for every held-out label with its
    3 frames (labelled frame last), shrunk by zoom: run once and scored at every threshold."""
    keys = [
        (clip, number)
        for clip, number in test_numbers
        if all((clip, number - step) in frames for step in range(3))
    ]
    heatmaps = {}
    for first in range(0, len(keys), batch_size):
        chunk = keys[first : first + batch_size]
        inputs, inverses = [], []
        for clip, number in chunk:
            window = network_input([frames[(clip, number - 2 + step)] for step in range(3)])
            window, window_transform = centred_zoom_out(window, transform, zoom)
            inputs.append(window)
            inverses.append(cv2.invertAffineTransform(window_transform))
        batch = as_device_input(np.stack(inputs), device)
        with (
            torch.no_grad(),
            torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed),
        ):
            outputs = network(batch)[:, 2].float().sigmoid().cpu().numpy()
        heatmaps.update(zip(chunk, zip(outputs, inverses, strict=True), strict=True))
    return heatmaps


def score(heatmaps, labels, test_numbers, min_score):
    """Found, wrong place and false alarms on the held-out labels at one score threshold."""
    hits = wrong = false_alarms = 0
    for key, (heatmap, inverse) in heatmaps.items():
        blobs, label = ball_blobs(heatmap, min_score), labels[key]
        if not blobs:
            continue
        found = blobs[0]  # the strongest
        if label.uv is None:
            false_alarms += 1
            continue
        uv = inverse @ np.array([found[0], found[1], 1.0])
        if np.hypot(*(uv - label.uv)) <= max(label.radius_px or 0, 15):
            hits += 1
        else:
            wrong += 1
    balls = sum(labels[key].uv is not None for key in test_numbers)
    return hits, balls, wrong, false_alarms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("clips", nargs="+", help="video labels.json pairs")
    parser.add_argument("--start", default=WEIGHTS, help="checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH, help="windows per step: 16 on a T4")
    parser.add_argument(
        "--threads", type=int, help="CPU threads; default all on a GPU box, else THREADS"
    )
    arguments = parser.parse_args()
    threads = arguments.threads or (os.cpu_count() if torch.cuda.is_available() else THREADS)
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    torch.backends.cudnn.benchmark = True  # one input size: let cuDNN pick its fastest kernels
    assert len(arguments.clips) % 2 == 0, "clips come in video labels.json pairs"
    labels, frames, test_numbers, train_numbers, transform = {}, {}, [], [], None
    pairs = zip(arguments.clips[::2], arguments.clips[1::2], strict=True)
    for clip, (video, labels_path) in enumerate(pairs):
        clip_labels = load_serve_label(pathlib.Path(labels_path)).ball_labels
        numbers = sorted(label.frame_number for label in clip_labels)
        labels.update({(clip, label.frame_number): label for label in clip_labels})
        test_numbers += [(clip, number) for number in numbers[::4]]
        train_numbers += [(clip, number) for i, number in enumerate(numbers) if i % 4]
        wanted = {number + step for number in numbers for step in range(-2, 3)}
        clip_frames, clip_transform = read_frames(clip, video, wanted)
        assert transform is None or np.allclose(transform, clip_transform), "clips differ in size"
        frames.update(clip_frames)
        transform = clip_transform
    balls = sum(labels[key].uv is not None for key in train_numbers)
    print(f"training on {balls} ball and {len(train_numbers) - balls} no-ball labels", flush=True)
    device = fastest_torch_device()
    network = load_wasb_network(arguments.start, device)
    train_windows = windows(train_numbers, frames)
    train(
        network,
        train_windows,
        labels,
        frames,
        transform,
        device,
        test_numbers,
        arguments.out,
        arguments.epochs,
        arguments.batch,
    )
    print(f"each epoch saved as {arguments.out}.epoch<N>", flush=True)


if __name__ == "__main__":
    main()
