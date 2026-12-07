"""The verdict card that pops out of the middle of the replay: the call, its reason and the ball.

One forest-green card for every call; colour goes on the signal only (a red cross for a fault).
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from lib.contracts import Verdict, VerdictResult
from tools.replay.ball_sprites import BallSprites

# Colours are RGB, as Pillow draws them.
FOREST, CREAM, ORANGE, CHARCOAL = (15, 64, 39), (235, 207, 173), (242, 106, 30), (28, 28, 26)
FAULT_RED = (200, 32, 38)
MARK_COLOURS = {
    VerdictResult.LEGAL: FOREST,
    VerdictResult.FAULT: FAULT_RED,
    VerdictResult.UNCERTAIN: ORANGE,
    VerdictResult.NOT_A_SERVE: CHARCOAL,
}
RULE_COLOURS = {VerdictResult.UNCERTAIN: ORANGE}  # the short rule under the word; cream otherwise
MARK_STROKES = {  # stroke paths in a 1 x 1 box over the ball
    VerdictResult.LEGAL: [[(0.22, 0.52), (0.42, 0.72), (0.8, 0.32)]],
    VerdictResult.FAULT: [[(0.3, 0.3), (0.7, 0.7)], [(0.7, 0.3), (0.3, 0.7)]],
    VerdictResult.UNCERTAIN: [[(0.28, 0.5), (0.72, 0.5)]],
    VerdictResult.NOT_A_SERVE: [[(0.28, 0.5), (0.72, 0.5)]],
}

HELVETICA = Path("/System/Library/Fonts/HelveticaNeue.ttc")
REGULAR, MEDIUM = 0, 10  # face indexes inside HelveticaNeue.ttc
SUPERSAMPLE = 2  # the card is drawn at twice its size and shrunk, for smooth edges
CARD_WIDTH, CARD_HEIGHT, CARD_RADIUS, CARD_PADDING = 780, 440, 30, 64
BALL_CENTRE, BALL_RADIUS, RING_RADIUS, OVERHANG = (660, 120), 128, 162, 80  # the ball breaks out
RING_TEXT = "SAURON  ·  SERVE REVIEW  ·  "
SPIN_DEG_PER_S, SPIN_EXTRA_DEG, SPIN_SETTLE_S = 40, 540, 0.9
FPS = 50


def ease(progress) -> float:
    """Return smoothstep of progress clipped to 0..1."""
    progress = np.clip(progress, 0, 1)
    return float(progress * progress * (3 - 2 * progress))


def stage(since_s: float, start_s: float, length_s: float) -> float:
    """Return 0 before start_s, easing to 1 over length_s: one step of a staggered entrance."""
    return ease((since_s - start_s) / length_s)


def back_out(progress) -> float:
    """Return an ease that overshoots slightly and settles, for a pop."""
    shifted = np.clip(progress, 0, 1) - 1
    return float(1 + 2.70158 * shifted**3 + 1.70158 * shifted**2)


@lru_cache
def helvetica(face: int, size: int) -> ImageFont.FreeTypeFont:
    """Return Helvetica Neue at size, scaled for supersampling."""
    return ImageFont.truetype(str(HELVETICA), size * SUPERSAMPLE, index=face)


def fitted(draw, text: str, face: int, largest: int, room_px: float) -> ImageFont.FreeTypeFont:
    """Return the biggest Helvetica, up to largest, at which text fits in room_px."""
    typeface = helvetica(face, largest)
    scale = min(1.0, room_px / draw.textlength(text, font=typeface))
    return typeface if scale == 1.0 else helvetica(face, int(largest * scale))


def verdict_word(result: VerdictResult) -> str:
    """Return the call as the card shows it, such as 'Not a serve'."""
    return result.value.replace("_", " ").capitalize()


def verdict_reason(verdict: Verdict) -> str:
    """Return the measured gap to the waist, or the judge's last reason when there is none."""
    if verdict.margin_m is None:
        return verdict.reasons[-1] if verdict.reasons else ""
    side = "below" if verdict.margin_m > 0 else "above"
    return f"{100 * abs(verdict.margin_m):.1f} cm {side} the waist"


def partial_path(points, drawn: float) -> list:
    """Return the first drawn fraction (0..1) of a polyline, by length."""
    points = np.asarray(points, float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    remaining = drawn * lengths.sum()
    kept = [points[0]]
    for start, end, length in zip(points[:-1], points[1:], lengths, strict=True):
        if remaining <= 0:
            break
        kept.append(start + (end - start) * min(1, remaining / length))
        remaining -= length
    return kept


def draw_mark(draw, result: VerdictResult, side_px: int, drawn: float) -> None:
    """Draw the tick, cross or dash over the ball, stroke by stroke as drawn goes 0 to 1."""
    strokes, colour = MARK_STROKES[result], MARK_COLOURS[result]
    width, cap = 16 * SUPERSAMPLE, 8 * SUPERSAMPLE
    for number, stroke in enumerate(strokes):
        share = np.clip(drawn * len(strokes) - number, 0, 1)
        if share <= 0:
            continue
        path = [(x * side_px, y * side_px) for x, y in partial_path(stroke, share)]
        draw.line(path, fill=colour, width=width, joint="curve")
        for x, y in (path[0], path[-1]):
            draw.ellipse((x - cap, y - cap, x + cap, y + cap), fill=colour)


def spin_deg(since_s: float) -> float:
    """Return the ball's turn: a fast spin on arrival that eases into a slow steady turn."""
    arrival = 1 - (1 - np.clip(since_s / SPIN_SETTLE_S, 0, 1)) ** 3
    return SPIN_DEG_PER_S * since_s + SPIN_EXTRA_DEG * arrival


def ball_layer(sprites: BallSprites, result: VerdictResult, size_px: float, since_s: float):
    """Return the 3D ball at this moment's spin, motion-blurred, with the verdict mark over it."""
    # Average the turns the ball sweeps through during this video frame.
    sweep = (spin_deg(since_s - 0.5 / FPS), spin_deg(since_s + 0.5 / FPS))
    samples = int(np.clip(abs(sweep[1] - sweep[0]) / (360 / len(sprites.turns)), 1, 24))
    angles = np.linspace(*sweep, samples) if samples > 1 else [spin_deg(since_s)]
    turns = [np.asarray(sprites.turns[sprites.turn_at(angle)], np.float32) for angle in angles]
    ball = Image.fromarray(np.mean(turns, axis=0).round().astype(np.uint8), "RGBA")
    side = 2 * BALL_RADIUS * SUPERSAMPLE
    ball = ball.resize((side, side), Image.LANCZOS)
    draw_mark(ImageDraw.Draw(ball), result, side, stage(since_s, 0.45, 0.35))
    return ball.resize((round(size_px), round(size_px)), Image.LANCZOS)


def draw_ring(layer, centre, radius_px: float, start_deg: float, colour) -> None:
    """Set RING_TEXT on a circle, letters upright to the curve, like a club seal."""
    typeface = helvetica(MEDIUM, 17)
    measure = ImageDraw.Draw(layer)
    widths = [measure.textlength(letter, font=typeface) + 4 * SUPERSAMPLE for letter in RING_TEXT]
    repeats = max(1, int(2 * np.pi * radius_px / sum(widths)))
    letters, widths = RING_TEXT * repeats, widths * repeats
    spread = 2 * np.pi * radius_px / sum(widths)
    angle = np.radians(start_deg)
    glyph_px = 40 * SUPERSAMPLE
    for letter, width in zip(letters, widths, strict=True):
        step = width * spread / radius_px
        middle = angle + step / 2
        glyph = Image.new("RGBA", (glyph_px, glyph_px))
        ImageDraw.Draw(glyph).text(
            (glyph_px / 2, glyph_px / 2), letter, anchor="mm", font=typeface, fill=colour
        )
        glyph = glyph.rotate(-np.degrees(middle) - 90, resample=Image.BICUBIC)
        x = centre[0] + radius_px * np.cos(middle) - glyph.width / 2
        y = centre[1] + radius_px * np.sin(middle) - glyph.height / 2
        layer.alpha_composite(glyph, (round(x), round(y)))
        angle += step


def draw_card_text(draw, verdict: Verdict, corner, since_s: float) -> None:
    """Draw SAURON, the call, a short rule and the reason down the card's left edge."""
    unit, result = SUPERSAMPLE, verdict.result
    left, top = corner[0] + CARD_PADDING * unit, corner[1]

    def cream(opacity):
        return (*CREAM, round(255 * opacity))

    draw.text(
        (left, top + CARD_PADDING * unit),
        "SAURON",
        anchor="lm",
        font=helvetica(MEDIUM, 24),
        fill=cream(0.7 * stage(since_s, 0.2, 0.3)),
    )
    word, rise = verdict_word(result), stage(since_s, 0.3, 0.35)
    word_room = (BALL_CENTRE[0] - RING_RADIUS - 28 - CARD_PADDING) * unit
    draw.text(
        (left - 6 * unit, top + 300 * unit + round(24 * unit * (1 - rise))),
        word,
        anchor="ls",
        font=fitted(draw, word, MEDIUM, 150, word_room),
        fill=cream(rise),
    )
    rule_y = top + 342 * unit
    rule_end = left + 56 * unit * stage(since_s, 0.45, 0.3)
    draw.line(
        (left, rule_y, rule_end, rule_y),
        fill=(*RULE_COLOURS.get(result, CREAM), 255),
        width=4 * unit,
    )
    reason, shown = verdict_reason(verdict), stage(since_s, 0.55, 0.35)
    reason_room = (CARD_WIDTH - 2 * CARD_PADDING) * unit
    draw.text(
        (left, top + 396 * unit + round(10 * unit * (1 - shown))),
        reason,
        anchor="ls",
        font=fitted(draw, reason, REGULAR, 36, reason_room),
        fill=cream(0.9 * shown),
    )


def draw_seal(canvas, sprites: BallSprites, result: VerdictResult, centre, since_s: float) -> None:
    """Pop the ball out of the card's corner inside a turning ring of lettering."""
    unit, arrive = SUPERSAMPLE, back_out((since_s - 0.1) / 0.5)
    if arrive <= 0:
        return
    badge = (RING_RADIUS + 24) * unit * min(1.0, arrive)  # a round tab, so the ring reads
    ImageDraw.Draw(canvas).ellipse(
        (centre[0] - badge, centre[1] - badge, centre[0] + badge, centre[1] + badge), fill=FOREST
    )
    ring = Image.new("RGBA", canvas.size)
    draw_ring(ring, centre, RING_RADIUS * unit, -90 + spin_deg(since_s) / 3, (*CREAM, 255))
    ring_opacity = stage(since_s, 0.35, 0.4)
    ring.putalpha(ring.getchannel("A").point(lambda alpha: round(alpha * ring_opacity)))
    canvas.alpha_composite(ring)
    size = 2 * BALL_RADIUS * unit * max(0.01, arrive)
    shadow, offset = Image.new("RGBA", canvas.size), 14 * unit
    shadow_box = [centre[0] - size / 2 + offset, centre[1] - size / 2 + offset]
    shadow_box += [shadow_box[0] + size, shadow_box[1] + size]
    ImageDraw.Draw(shadow).ellipse(shadow_box, fill=(0, 0, 0, 70))
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(14 * unit)))
    ball = ball_layer(sprites, result, size, since_s)
    corner = (round(centre[0] - ball.width / 2), round(centre[1] - ball.height / 2))
    canvas.alpha_composite(ball, corner)


def verdict_card(verdict: Verdict, sprites: BallSprites, since_s: float) -> Image.Image:
    """Return the card, at SUPERSAMPLE size, with room around it for the ball's overhang."""
    unit, margin = SUPERSAMPLE, OVERHANG * SUPERSAMPLE
    width, height = CARD_WIDTH * unit, CARD_HEIGHT * unit
    canvas = Image.new("RGBA", (width + 2 * margin, height + 2 * margin))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (margin, margin, margin + width, margin + height), CARD_RADIUS * unit, fill=FOREST
    )
    draw_card_text(draw, verdict, (margin, margin), since_s)
    centre = (margin + BALL_CENTRE[0] * unit, margin + BALL_CENTRE[1] * unit)
    draw_seal(canvas, sprites, verdict.result, centre, since_s)
    return canvas


def pop_verdict_card(frame, verdict: Verdict, sprites: BallSprites, since_s: float):
    """Return the BGR frame blurred and dimmed, with the card popping out of its middle."""
    if since_s <= 0:
        return frame
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    focus = stage(since_s, 0, 0.35)
    image = image.filter(ImageFilter.GaussianBlur(8 * focus))
    image.alpha_composite(Image.new("RGBA", image.size, (6, 16, 10, round(140 * focus))))
    card = verdict_card(verdict, sprites, since_s)
    scale = (0.86 + 0.14 * back_out((since_s - 0.05) / 0.45)) / SUPERSAMPLE
    card = card.resize((round(card.width * scale), round(card.height * scale)), Image.LANCZOS)
    card_opacity = stage(since_s, 0.05, 0.12)
    card.putalpha(card.getchannel("A").point(lambda alpha: round(alpha * card_opacity)))
    # Centre the card itself, not its canvas, so the ball's overhang hangs outside the middle.
    width, height = image.size
    image.alpha_composite(card, ((width - card.width) // 2, (height - card.height) // 2 + 20))
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
