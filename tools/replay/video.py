"""python main.py replay-video <serve folder>: render a saved serve's replay to replay.mp4.

Runs off the server, on demand. Real speed into a slow freeze on contact while the camera orbits
down to the waist side-on, then the waist line and measured gap, then the verdict card. Works for
every call, with or without a contact or a measured waist.
"""

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.replay.ball_sprites import BallSprites, load_ball_sprites
from tools.replay.replay import Replay, load_replay
from tools.replay.replay_scene import (
    HEIGHT,
    INK,
    PAPER,
    WIDTH,
    Shot,
    ball_radius_px,
    blend_onto,
    draw_ball,
    draw_court,
    draw_lawn,
    draw_near_walls,
    draw_player,
    draw_trail,
    line,
)
from tools.replay.verdict_card import (
    CREAM,
    FOREST,
    FPS,
    MEDIUM,
    SUPERSAMPLE,
    back_out,
    ease,
    helvetica,
    pop_verdict_card,
    stage,
)

VIDEO_FILE = "replay.mp4"
PLAY_FROM_S = 0.5  # a beat on the wide shot before the ball moves
SLOW_REPLAY_S = 0.3  # replay seconds before the freeze, eased out over three times as long
CAMERA_AFTER_FREEZE_S, WAIST_AFTER_FREEZE_S, VERDICT_AFTER_FREEZE_S = 1.6, 1.0, 2.6
VERDICT_HOLD_S = 2.0  # the screen shows the verdict too: the card only needs a beat
WAIST_HALF_LENGTH_M = 2.5
OPENING_SCALE = 60  # px per metre: the server's half of the court fills the opening shot
WIDEST_SCALE, CLOSEST_SCALE = 140, 520  # px per metre the strike is framed between
FILL = 0.7  # share of the frame the strike fills, leaving room for the labels and the ball
FRAMED_BALL_S = 0.3  # the ball this long either side of the strike is kept in frame
# shortcut: holds one picture, fine as each video renders in its own process.
LAST_COURT_PICTURE: dict = {}
END_TURN_RAD = 0.12  # a touch off side-on, so the body shows some depth
GAP_LABEL_FONT = Path("/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf")
LABEL_OUTLINE = (38, 40, 42)  # RGB
STRUCK_TEXT = "Struck here"
STRUCK_OFFSET_PX = (
    46,
    64,
)  # the label's left-middle from the ball, on the side away from the waist


@dataclass(frozen=True)
class Timing:
    """When each part of one serve's video happens, in video seconds unless named replay."""

    freeze_on_replay_s: float  # the contact, or the last sample when there is none
    slow_replay_s: float
    freeze_s: float
    camera_end_s: float
    waist_s: float
    verdict_s: float
    length_s: float


def video_timing(replay: Replay) -> Timing:
    """Return the video's timing, fitted to how long this serve took to reach its contact."""
    if replay.contact is not None:
        freeze_on = replay.contact.time_s
    else:
        freeze_on = replay.times_s[-1] if replay.times_s else 0.0
    slow = min(SLOW_REPLAY_S, freeze_on)
    freeze_s = PLAY_FROM_S + freeze_on + 2 * slow  # the slow part plays three times as long
    verdict_s = freeze_s + VERDICT_AFTER_FREEZE_S
    return Timing(
        freeze_on_replay_s=freeze_on,
        slow_replay_s=slow,
        freeze_s=freeze_s,
        camera_end_s=freeze_s + CAMERA_AFTER_FREEZE_S,
        waist_s=freeze_s + WAIST_AFTER_FREEZE_S,
        verdict_s=verdict_s,
        length_s=verdict_s + VERDICT_HOLD_S,
    )


def replay_time_s(timing: Timing, seconds: float) -> float:
    """Return the replay time shown at a video second: real speed, then a cubic ease to a stop."""
    played = seconds - PLAY_FROM_S
    real_until = timing.freeze_on_replay_s - timing.slow_replay_s
    eased_for = 3 * timing.slow_replay_s
    if played <= real_until:
        return max(0.0, played)
    if played >= real_until + eased_for:
        return timing.freeze_on_replay_s
    progress = (played - real_until) / eased_for
    return real_until + timing.slow_replay_s * (1 - (1 - progress) ** 3)


def sample_index(replay: Replay, time_s: float) -> int | None:
    """Return the last timeline sample at or before time_s, or None with no timeline."""
    if not replay.times_s:
        return None
    return max(0, bisect_right(replay.times_s, time_s) - 1)


def ball_position(replay: Replay, index: int):
    """Return where to draw the ball: the contact once there, else the last measured point."""
    if replay.contact is not None and index == replay.contact.index:
        return replay.contact.position
    seen = [point for point in replay.ball[: index + 1] if point is not None]
    return seen[-1] if seen else None


@dataclass(frozen=True)
class Framing:
    """Where the camera ends up: the middle of the strike, and the zoom that fits it in frame."""

    target: np.ndarray
    scale_px_per_m: float


def strike_points(replay: Replay) -> list[np.ndarray]:
    """The body where the camera stops, the waist, and the ball just before and after it."""
    index = replay.contact.index if replay.contact is not None else len(replay.times_s) - 1
    stop_s = replay.times_s[index] if replay.times_s else 0.0
    points = [
        point
        for point, time_s in zip(replay.ball, replay.times_s, strict=True)
        if point is not None and abs(time_s - stop_s) <= FRAMED_BALL_S
    ]
    if replay.contact is not None:
        points.append(replay.contact.position)
        if replay.verdict.waist_height_m is not None:
            points.append(np.array([*replay.contact.position[:2], replay.verdict.waist_height_m]))
    body = next((joints for joints in reversed(replay.body[: index + 1]) if joints), None)
    return points + list((body or {}).values())


def framing(replay: Replay) -> Framing:
    """Fit the strike, side-on, in the middle of the frame with room around it."""
    points = strike_points(replay)
    if not points:
        return Framing(np.array([0.0, replay.court.length_m / 2, 1.0]), CLOSEST_SCALE)
    target = (np.min(points, axis=0) + np.max(points, axis=0)) / 2
    side_on = Shot(end_angle_rad(replay, target), 0.0, 1.0, target)
    offsets = np.asarray(points) - target
    across_m = 2 * np.abs(offsets @ side_on.across).max() + 0.1
    up_m = 2 * np.abs(offsets @ side_on.up).max() + 0.1
    scale = min(FILL * WIDTH / across_m, FILL * HEIGHT / up_m)
    return Framing(target, float(np.clip(scale, WIDEST_SCALE, CLOSEST_SCALE)))


def end_angle_rad(replay: Replay, target) -> float:
    """Side-on, net on the right: from the far half the same view runs from the other side."""
    return (0.0 if target[1] <= replay.court.net.y_m else np.pi) + END_TURN_RAD


def ramp(seconds, start, end, start_s, end_s) -> float:
    """Return a value eased from start to end between two video seconds."""
    return start + (end - start) * ease((seconds - start_s) / (end_s - start_s))


def camera_shot(replay: Replay, timing: Timing, framing: Framing, seconds: float) -> Shot:
    """Orbit from high over the server's half down to side-on, zooming in to fit the strike.

    The scale grows on a log curve while the target glides from the half's middle at the same pace.
    """
    end_s, end_scale = timing.camera_end_s, framing.scale_px_per_m
    scale = np.exp(ramp(seconds, np.log(OPENING_SCALE), np.log(end_scale), 0.2, end_s))
    half_y = replay.court.length_m / 4
    if framing.target[1] > replay.court.net.y_m:
        half_y = replay.court.length_m - half_y
    opening = np.array([0.0, half_y, 1.0])
    still_to_go = (1 / scale - 1 / end_scale) / (1 / OPENING_SCALE - 1 / end_scale)
    target = framing.target + (opening - framing.target) * still_to_go
    end_angle = end_angle_rad(replay, framing.target)
    # A slow drift into the stop, then still: the court is drawn once for the rest of the video.
    drift = 0.012 * min(seconds - end_s - 0.4, 0.0)
    angle = end_angle + ramp(seconds, -0.87, 0.0, 0.0, end_s + 0.4) + drift
    return Shot(angle, ramp(seconds, 0.85, 0.0, 0.3, end_s - 0.2), scale, target)


def draw_waist(frame, replay: Replay, shot: Shot, since_s: float, labels: list) -> None:
    """Wipe in the waist as a court line at contact, then bracket the measured gap to the ball."""
    contact, verdict = replay.contact, replay.verdict
    if contact is None or verdict.waist_height_m is None or since_s < 0:
        return
    centre = np.array([*contact.position[:2], verdict.waist_height_m])
    left = centre - shot.across * WAIST_HALF_LENGTH_M
    end = left + 2 * shot.across * WAIST_HALF_LENGTH_M * ease(since_s / 0.5)
    line(frame, shot.project([left, end]), (40, 38, 36), 6)
    line(frame, shot.project([left, end]), INK, 3)
    if since_s >= 0.6 and verdict.margin_m is not None:
        bottom = np.asarray(contact.position) + shot.across * 0.12
        top = np.array([*bottom[:2], verdict.waist_height_m])
        tick = shot.across * 0.025
        for start, finish in (
            (bottom, top),
            (bottom - tick, bottom + tick),
            (top - tick, top + tick),
        ):
            line(frame, shot.project([start, finish]), INK, 2)
        anchor = shot.project((bottom + top) / 2 + shot.across * 0.04)
        labels.append((f"{100 * abs(verdict.margin_m):.1f} cm", anchor))


@lru_cache
def label_font() -> ImageFont.FreeTypeFont:
    """Return the condensed face used for measurements."""
    return ImageFont.truetype(str(GAP_LABEL_FONT), 30)


def draw_labels(frame, labels: list):
    """Return the frame with each (text, pixel) label drawn white on a dark outline."""
    if not labels:
        return frame
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, (right_px, down_px) in labels:
        draw.text(
            (int(right_px), int(down_px)),
            text,
            anchor="lm",
            font=label_font(),
            fill="white",
            stroke_width=2,
            stroke_fill=LABEL_OUTLINE,
        )
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def struck_label(since_s: float):
    """Return the 'Struck here' pill as float BGR and alpha, popping in as since_s grows."""
    typeface = helvetica(MEDIUM, 20)
    text_px = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(STRUCK_TEXT, font=typeface)
    pill_height, padding = 40 * SUPERSAMPLE, 18 * SUPERSAMPLE
    pill = Image.new("RGBA", (round(text_px) + 2 * padding, pill_height))
    draw = ImageDraw.Draw(pill)
    draw.rounded_rectangle(
        (0, 0, pill.width - 1, pill_height - 1), pill_height // 2, fill=(*FOREST, 255)
    )
    draw.text(
        (padding, pill_height // 2), STRUCK_TEXT, anchor="lm", font=typeface, fill=(*CREAM, 255)
    )
    scale = (0.85 + 0.15 * back_out(stage(since_s, 0.15, 0.35))) / SUPERSAMPLE
    pill = pill.resize((round(pill.width * scale), round(pill.height * scale)), Image.LANCZOS)
    rgba = np.asarray(pill, np.float32) / 255
    return rgba[..., 2::-1], rgba[..., 3:]


def draw_struck_marker(frame, replay: Replay, centre_px, radius_px: int, since_s: float) -> None:
    """At the freeze: one ring pulse from the ball, then a 'Struck here' pill on a leader line."""
    if since_s < 0:
        return
    forest_bgr = FOREST[::-1]
    pulse = stage(since_s, 0, 0.6)
    if pulse < 1:
        overlay = frame.copy()
        cv2.circle(
            overlay, centre_px, round(radius_px * (1.2 + 2.3 * pulse)), forest_bgr, 3, cv2.LINE_AA
        )
        cv2.addWeighted(overlay, 1 - pulse, frame, pulse, 0, frame)
    shown = stage(since_s, 0.15, 0.3)
    if shown <= 0:
        return
    # Point away from the waist line, so the label never covers it, the gap or the contact.
    margin = replay.verdict.margin_m
    away = -1 if margin is not None and margin < 0 else 1  # up the screen when above the waist
    anchor = (centre_px[0] + STRUCK_OFFSET_PX[0], centre_px[1] + away * STRUCK_OFFSET_PX[1])
    elbow_px = round(radius_px * 0.75)
    elbow = (centre_px[0] + elbow_px, centre_px[1] + away * elbow_px)
    leader = frame.copy()
    cv2.line(leader, elbow, anchor, forest_bgr, 2, cv2.LINE_AA)
    cv2.addWeighted(leader, shown, frame, 1 - shown, 0, frame)
    colour, alpha = struck_label(since_s)
    blend_onto(frame, colour, alpha * shown, anchor[0], anchor[1] - alpha.shape[0] // 2)


def closeness(shot: Shot) -> float:
    """0 on the opening shot, 1 once well zoomed in: how thick the body is drawn."""
    return float(np.clip((shot.scale_px_per_m - OPENING_SCALE) / 300, 0, 1))


def court_picture(court, shot: Shot) -> np.ndarray:
    """The lawn and court from this shot; kept while the camera is still (most of the video)."""
    key = (id(court), shot.angle_rad, shot.tilt_rad, shot.scale_px_per_m, *shot.target)
    if LAST_COURT_PICTURE.get("key") != key:
        frame = np.full((HEIGHT, WIDTH, 3), PAPER, np.uint8)
        draw_lawn(frame, shot)
        draw_court(frame, court, shot)
        LAST_COURT_PICTURE.update(key=key, frame=frame)
    return LAST_COURT_PICTURE["frame"].copy()


def render_frame(replay: Replay, timing: Timing, sprites: BallSprites, seconds: float):
    """Return the BGR video frame at this video second."""
    time_s = replay_time_s(timing, seconds)
    index = sample_index(replay, time_s)
    shot = camera_shot(replay, timing, framing(replay), seconds)
    frame = court_picture(replay.court, shot)
    ball = None
    if index is not None:
        draw_player(frame, replay.body[index], shot, closeness(shot))
        draw_trail(frame, replay.ball[: index + 1], shot)
        ball = ball_position(replay, index)
    labels = []
    draw_waist(frame, replay, shot, seconds - timing.waist_s, labels)
    if ball is not None:
        centre_px = tuple(int(value) for value in shot.project(ball))
        draw_ball(frame, centre_px, ball_radius_px(shot), sprites, time_s)
        if replay.contact is not None and seconds < timing.verdict_s:
            since_freeze = seconds - timing.freeze_s
            draw_struck_marker(frame, replay, centre_px, ball_radius_px(shot), since_freeze)
    draw_near_walls(frame, replay.court, shot)
    frame = draw_labels(frame, labels)
    return pop_verdict_card(frame, replay.verdict, sprites, seconds - timing.verdict_s)


def write_video(path: Path, frames) -> None:
    """Encode BGR frames to an H.264 MP4 that browsers and QuickTime play."""
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=FPS, options={"crf": "18"})
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
        container.mux(stream.encode())


def render_replay_video(replay: Replay, sprites: BallSprites, path: Path) -> None:
    """Render the whole replay video for one serve to path."""
    timing = video_timing(replay)
    frame_count = round(timing.length_s * FPS)
    write_video(
        path, (render_frame(replay, timing, sprites, number / FPS) for number in range(frame_count))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="serve folder holding serve.json")
    folder = parser.parse_args().folder
    render_replay_video(load_replay(folder), load_ball_sprites(), folder / VIDEO_FILE)
    print(f"saved {folder / VIDEO_FILE}")
