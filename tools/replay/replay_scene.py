"""Draws the replay's 3D scene into a video frame: lawn, court, walls, player, ball and its trail.

The camera is orthographic, so heights compare honestly: a metre is one size anywhere on screen.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from lib.contracts import Joint
from tools.replay.ball_sprites import BallSprites
from tools.replay.court_geometry import CourtGeometry, WallKind, WallQuad

WIDTH, HEIGHT = 1280, 720
# Colours are BGR, as OpenCV draws them.
PAPER = (248, 247, 246)
INK = (238, 241, 238)
APRON = (216, 205, 197)
COURT_BLUE = (225, 76, 30)
GLASS = (197, 170, 143)
STEEL = (50, 49, 47)
BALL_YELLOW = (62, 226, 247)
BALL_EDGE = (79, 52, 29)
TORSO = (79, 88, 84)
HEAD = (77, 87, 83)
NECK = (83, 92, 90)

BALL_RADIUS_M = 0.0328
SPHERE_FILL = 0.96  # the rendered sphere fills this share of its frame; the felt fuzz the rest
SPIN_DEG_PER_S = 900  # the ball's turn in flight, in replay time
SMALLEST_MODEL_BALL_PX = 6  # below this radius a flat dot reads better than the model

LAWN_X_M, LAWN_Y_M, LAWN_PX = (-25.0, 25.0), (-20.0, 40.0), 2048
LAWN_STRIPE_M = 2.5  # mowing stripe width
LAWN_GREEN = np.array([62, 128, 70], np.float32)

LIMBS = [
    (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    (Joint.LEFT_SHOULDER, Joint.LEFT_HIP, Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_HIP, Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
    (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER),
    (Joint.LEFT_HIP, Joint.RIGHT_HIP),
]
TORSO_CORNERS = (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER, Joint.RIGHT_HIP, Joint.LEFT_HIP)


@dataclass(frozen=True, eq=False)
class Shot:
    """An orthographic camera turned angle_rad about the vertical and tilted down by tilt_rad."""

    angle_rad: float
    tilt_rad: float
    scale_px_per_m: float
    target: np.ndarray

    @property
    def across(self) -> np.ndarray:
        """Return the world direction that points right on screen."""
        return np.array([-np.sin(self.angle_rad), np.cos(self.angle_rad), 0.0])

    @property
    def up(self) -> np.ndarray:
        """Return the world direction that points up on screen."""
        tilt = np.sin(self.tilt_rad)
        return np.array(
            [-np.cos(self.angle_rad) * tilt, -np.sin(self.angle_rad) * tilt, np.cos(self.tilt_rad)]
        )

    @property
    def toward_viewer(self) -> np.ndarray:
        """Return the world direction out of the screen, toward the viewer."""
        return np.cross(self.across, self.up)

    def project(self, points) -> np.ndarray:
        """Return the pixel position of each world point, in metres."""
        offset = np.asarray(points, float) - self.target
        right_px = WIDTH / 2 + self.scale_px_per_m * (offset @ self.across)
        down_px = HEIGHT / 2 - self.scale_px_per_m * (offset @ self.up)
        return np.stack((right_px, down_px), axis=-1).round().astype(np.int32)


def line(frame, points, colour, width=1) -> None:
    """Draw an anti-aliased polyline through pixel points."""
    cv2.polylines(frame, [np.array(points, np.int32)], False, colour, width, cv2.LINE_AA)


def blend_onto(frame, colour, alpha, left, top) -> None:
    """Alpha-blend a float BGR patch (0..1) onto the frame at (left, top), clipped to the frame."""
    height, width = alpha.shape[:2]
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + width, WIDTH), min(top + height, HEIGHT)
    if x0 >= x1 or y0 >= y1:
        return
    patch = frame[y0:y1, x0:x1].astype(np.float32) / 255
    cut = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
    blended = colour[cut] * alpha[cut] + patch * (1 - alpha[cut])
    frame[y0:y1, x0:x1] = (blended * 255).round().astype(np.uint8)


@lru_cache
def lawn_texture() -> np.ndarray:
    """Return a mown lawn seen from above: blade noise, soft patches and alternating stripes."""
    noise = np.random.default_rng(7).normal(0, 1, (LAWN_PX, LAWN_PX)).astype(np.float32)
    fine = cv2.GaussianBlur(noise, (0, 0), 0.8)
    patches = cv2.GaussianBlur(noise, (0, 0), 40)
    rows_m = np.linspace(*LAWN_Y_M, LAWN_PX)[:, None]
    stripes = np.where((rows_m // LAWN_STRIPE_M) % 2 == 0, 1.0, -1.0)
    shade = 1 + 0.09 * fine / fine.std() + 0.08 * patches / patches.std() + 0.07 * stripes
    return np.clip(LAWN_GREEN * shade[..., None], 0, 255).astype(np.uint8)


def draw_lawn(frame, shot: Shot) -> None:
    """Lay the lawn on the ground just below the court (orthographic, so one affine warp)."""
    (x0, x1), (y0, y1) = LAWN_X_M, LAWN_Y_M
    corners = shot.project([[x0, y0, -0.05], [x1, y0, -0.05], [x0, y1, -0.05]]).astype(np.float32)
    texture_corners = np.float32([[0, 0], [LAWN_PX - 1, 0], [0, LAWN_PX - 1]])
    warp = cv2.getAffineTransform(texture_corners, corners)
    lawn = cv2.warpAffine(lawn_texture(), warp, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    covered = cv2.warpAffine(np.full((LAWN_PX, LAWN_PX), 255, np.uint8), warp, (WIDTH, HEIGHT)) > 0
    # Seen nearly edge-on the lawn smears into a band, so it fades out as the camera levels off.
    opacity = float(np.clip((shot.tilt_rad - 0.08) / 0.25, 0, 1))
    frame[covered] = (opacity * lawn[covered] + (1 - opacity) * frame[covered]).astype(np.uint8)


def draw_court(frame, court: CourtGeometry, shot: Shot) -> None:
    """Draw the apron, the floor and its lines, the walls behind the court and the net."""
    half_width, half_length = court.width_m / 2, court.length_m / 2
    middle = (0.0, half_length)
    cv2.fillConvexPoly(
        frame,
        floor_rectangle(shot, middle, (half_width + 0.65, half_length + 0.65), -0.04),
        APRON,
        cv2.LINE_AA,
    )
    cv2.fillConvexPoly(
        frame,
        floor_rectangle(shot, middle, (half_width, half_length), 0.0),
        COURT_BLUE,
        cv2.LINE_AA,
    )
    for stripe in court.lines:
        cv2.fillConvexPoly(
            frame, floor_rectangle(shot, stripe.centre, np.array(stripe.size) / 2), INK
        )
    draw_walls(frame, court, shot, near=False)
    draw_net(frame, court, shot)


def floor_rectangle(shot: Shot, centre, half_size, height_m=0.0) -> np.ndarray:
    """Return the pixel corners of a flat rectangle on the ground."""
    (x, y), (half_x, half_y) = centre, half_size
    corners = [(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)]
    return shot.project([[x + along_x, y + along_y, height_m] for along_x, along_y in corners])


def draw_net(frame, court: CourtGeometry, shot: Shot) -> None:
    """Draw the net's mesh and its sagging top band."""
    half, net = court.width_m / 2, court.net
    start = np.array([-half, net.y_m, 0.0])
    draw_wire(
        frame,
        start,
        start + [2 * half, 0, 0],
        start + [0, 0, net.centre_height_m],
        shot,
        court.wire_spacing_m,
    )
    top = [[-half, net.y_m, net.end_height_m], [0, net.y_m, net.centre_height_m]]
    top.append([half, net.y_m, net.end_height_m])
    line(frame, shot.project(top), INK, 3)


def is_near(wall: WallQuad, court: CourtGeometry, shot: Shot) -> bool:
    """Return whether the wall stands between the viewer and the middle of the court."""
    from_middle = np.mean(wall.corners, axis=0) - [0, court.length_m / 2, 0]
    return float(from_middle[:2] @ shot.toward_viewer[:2]) > 0


def draw_walls(frame, court: CourtGeometry, shot: Shot, near: bool) -> None:
    """Draw either the walls nearest the viewer or the ones behind the court."""
    for wall in court.walls:
        if is_near(wall, court, shot) == near:
            draw_panel(frame, wall, court, shot)


def draw_near_walls(frame, court: CourtGeometry, shot: Shot) -> None:
    """Draw the walls in front of the court, fading them out as the camera zooms past them."""
    opacity = float(np.clip(1 - (shot.scale_px_per_m - 50) / 60, 0, 1))
    if opacity > 0:
        foreground = frame.copy()
        draw_walls(foreground, court, shot, near=True)
        cv2.addWeighted(foreground, opacity, frame, 1 - opacity, 0, frame)


def draw_panel(frame, wall: WallQuad, court: CourtGeometry, shot: Shot) -> None:
    """Draw tinted glass with its fixings, or wire mesh with welded crossbars, in a steel frame."""
    start, end, top, left = np.array(wall.corners)
    polygon = shot.project(wall.corners)
    if cv2.boundingRect(polygon)[2] < 2:
        return
    if wall.kind == WallKind.GLASS:
        overlay = frame.copy()
        cv2.fillConvexPoly(overlay, polygon, GLASS)
        cv2.addWeighted(overlay, 0.40, frame, 0.60, 0, frame)
        for fraction in (0.18, 0.83):
            fixing = tuple(int(value) for value in shot.project(start + (left - start) * fraction))
            cv2.circle(frame, fixing, 2, (79, 83, 78), -1, cv2.LINE_AA)
    else:
        draw_wire(frame, start, end, left, shot, court.wire_spacing_m)
        for height_m in np.arange(start[2] + 1, left[2], 1):
            line(
                frame, shot.project([[*start[:2], height_m], [*end[:2], height_m]]), (63, 66, 61), 2
            )
    frame_top = shot.project(start + [0, 0, court.frame_width_m])
    steel_px = max(1, round(np.linalg.norm(frame_top - polygon[0])))
    if wall.kind == WallKind.GLASS:
        line(frame, [polygon[0], polygon[3]], (155, 151, 145), max(1, steel_px // 4))
        line(frame, [polygon[1], polygon[2]], (155, 151, 145), max(1, steel_px // 4))
        line(frame, [polygon[0], polygon[1]], STEEL, steel_px)
        line(frame, [polygon[2], polygon[3]], STEEL, steel_px)
    else:
        line(frame, [*polygon, polygon[0]], STEEL, steel_px)
    line(frame, [polygon[3], polygon[2]], (119, 123, 116), 1)


def draw_wire(frame, start, end, left, shot: Shot, spacing_m: float) -> None:
    """Draw a wire grid, lighter when its squares shrink toward a pixel and gone below that."""
    for direction, span in ((end - start, left - start), (left - start, end - start)):
        count = np.linalg.norm(direction) / spacing_m
        step_px = np.linalg.norm(shot.project(start + direction) - shot.project(start)) / count
        if step_px < 1.25:
            continue
        colour = (97, 102, 97) if step_px > 4 else (131, 135, 129)
        for offset in np.arange(0, 1, 1 / count):
            point = start + direction * offset
            line(frame, shot.project([point, point + span]), colour)


def draw_player(frame, joints, shot: Shot, closeness: float) -> None:
    """Draw the measured body, skipping any joint the pose model did not find."""
    if not joints:
        return
    width_px = round(2 + 5 * closeness)
    shoulders = [joints[joint] for joint in LIMBS[4] if joint in joints]
    if Joint.NOSE in joints and len(shoulders) == 2:
        line(frame, shot.project([np.mean(shoulders, axis=0), joints[Joint.NOSE]]), NECK, width_px)
    if all(joint in joints for joint in TORSO_CORNERS):
        torso = shot.project([joints[joint] for joint in TORSO_CORNERS])
        cv2.fillConvexPoly(frame, torso, TORSO, cv2.LINE_AA)
    for limb in LIMBS:
        for first, second in zip(limb, limb[1:], strict=False):
            if first in joints and second in joints:
                line(frame, shot.project([joints[first], joints[second]]), INK, width_px)
    if Joint.NOSE in joints:
        head = tuple(int(value) for value in shot.project(joints[Joint.NOSE]))
        cv2.circle(frame, head, round(4 + 8 * closeness), HEAD, -1, cv2.LINE_AA)


def draw_trail(frame, ball_track, shot: Shot) -> None:
    """Draw the ball's path so far, one stroke per measured flight, never across a gap."""
    flight = []
    for point in [*ball_track, None]:
        if point is not None:
            flight.append(point)
            continue
        if len(flight) > 1:
            line(frame, shot.project(flight), BALL_EDGE, 5)
            line(frame, shot.project(flight), BALL_YELLOW, 3)
        flight = []


def draw_ball(frame, centre_px, radius_px: int, sprites: BallSprites, time_s: float) -> None:
    """Draw the 3D ball at its true size, turning as it flies; a flat dot when tiny."""
    if radius_px < SMALLEST_MODEL_BALL_PX:
        cv2.circle(frame, centre_px, radius_px + 2, BALL_EDGE, -1, cv2.LINE_AA)
        cv2.circle(frame, centre_px, radius_px, BALL_YELLOW, -1, cv2.LINE_AA)
        return
    sprite = sprites.small_turns[sprites.turn_at(SPIN_DEG_PER_S * time_s)]
    side = max(2, round(2 * radius_px / SPHERE_FILL))
    rgba = cv2.resize(sprite, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    left, top = centre_px[0] - side // 2, centre_px[1] - side // 2
    blend_onto(frame, rgba[..., 2::-1], rgba[..., 3:], left, top)


def ball_radius_px(shot: Shot) -> int:
    """Return the ball's true radius on screen, at least 4 px so it never vanishes."""
    return max(4, round(BALL_RADIUS_M * shot.scale_px_per_m))
