"""The doubles court as shapes to draw: floor lines, net, and glass and mesh wall quads, in metres.

Built only from court.yaml, in the world frame (origin at the centre of the near back wall,
X across, Y toward the net, Z up), so the replay draws exactly the court the judge measures in.
"""

from dataclasses import dataclass
from enum import StrEnum
from math import floor

from lib.config import CourtConfig
from lib.serialisation import JsonRecord


class WallKind(StrEnum):
    GLASS = "glass"
    MESH = "mesh"


@dataclass(frozen=True)
class FloorLine(JsonRecord):
    """A painted line: a rectangle on the floor, centre (x, y) and size (across, along)."""

    name: str
    centre: tuple[float, float]
    size: tuple[float, float]


@dataclass(frozen=True)
class WallQuad(JsonRecord):
    """A vertical rectangle of glass or mesh, as its 4 corners (bottom then top)."""

    kind: WallKind
    corners: list[tuple[float, float, float]]


@dataclass(frozen=True)
class NetShape(JsonRecord):
    """The net across the court at y_m, sagging from end_height_m to centre_height_m."""

    y_m: float
    width_m: float
    centre_height_m: float
    end_height_m: float


@dataclass(frozen=True)
class CourtGeometry(JsonRecord):
    """Everything needed to draw the court."""

    width_m: float
    length_m: float
    lines: list[FloorLine]
    net: NetShape
    walls: list[WallQuad]
    frame_width_m: float
    wire_spacing_m: float
    net_band_m: float


def wall_quad(kind: WallKind, start, end, bottom_m: float, top_m: float) -> WallQuad:
    """Return a vertical quad from floor point start to floor point end, between two heights."""
    (x0, y0), (x1, y1) = start, end
    corners = [(x0, y0, bottom_m), (x1, y1, bottom_m), (x1, y1, top_m), (x0, y0, top_m)]
    return WallQuad(kind, corners)


def floor_lines(court: CourtConfig) -> list[FloorLine]:
    """Return both service lines and both halves' centre lines."""
    near_service_y_m = court.service_line_y_m
    far_service_y_m = court.length_m - near_service_y_m
    centre_line_length_m = (
        court.service_line_distance_from_net_m + court.centre_line_past_service_line_m
    )
    centre_offset_m = court.net_y_m - centre_line_length_m / 2
    width = court.line_width_m
    return [
        FloorLine("service_line_near", (0.0, near_service_y_m), (court.width_m, width)),
        FloorLine("service_line_far", (0.0, far_service_y_m), (court.width_m, width)),
        FloorLine("centre_line_near", (0.0, centre_offset_m), (width, centre_line_length_m)),
        FloorLine(
            "centre_line_far",
            (0.0, court.length_m - centre_offset_m),
            (width, centre_line_length_m),
        ),
    ]


def back_walls(court: CourtConfig) -> list[WallQuad]:
    """Return glass then mesh across both ends of the court."""
    half_width_m = court.width_m / 2
    glass_m = court.back_wall.glass_height_m
    top_m = glass_m + court.back_wall.mesh_height_m
    quads = []
    for y_m in (0.0, court.length_m):
        start, end = (-half_width_m, y_m), (half_width_m, y_m)
        quads.append(wall_quad(WallKind.GLASS, start, end, 0.0, glass_m))
        quads.append(wall_quad(WallKind.MESH, start, end, glass_m, top_m))
    return quads


def side_end(court: CourtConfig, x_m: float, from_back_m) -> list[WallQuad]:
    """Return one side's stepped glass and the mesh above it, at one end of the court.

    from_back_m(distance) turns a distance from that end's back wall into a world y.
    """
    back_wall_top_m = court.back_wall.glass_height_m + court.back_wall.mesh_height_m
    quads, distance_m = [], 0.0
    for index, step in enumerate(court.side_glass_steps):
        start = (x_m, from_back_m(distance_m))
        end = (x_m, from_back_m(distance_m + step.length_m))
        mesh_top_m = back_wall_top_m if index == 0 else court.side_mesh_height_m
        quads.append(wall_quad(WallKind.GLASS, start, end, 0.0, step.height_m))
        quads.append(wall_quad(WallKind.MESH, start, end, step.height_m, mesh_top_m))
        distance_m += step.length_m
    return quads


def side_middle(court: CourtConfig, x_m: float, door_on_near_half: bool) -> list[WallQuad]:
    """Return one side's mesh between the two glass ends, with the door beside the net."""
    glass_length_m = sum(step.length_m for step in court.side_glass_steps)
    start_y_m, end_y_m = glass_length_m, court.length_m - glass_length_m
    if door_on_near_half:
        door_start_m, door_end_m = court.net_y_m - court.door.width_m, court.net_y_m
    else:
        door_start_m, door_end_m = court.net_y_m, court.net_y_m + court.door.width_m
    mesh_m = court.side_mesh_height_m
    return [
        wall_quad(WallKind.MESH, (x_m, start_y_m), (x_m, door_start_m), 0.0, mesh_m),
        wall_quad(
            WallKind.MESH, (x_m, door_start_m), (x_m, door_end_m), court.door.height_m, mesh_m
        ),
        wall_quad(WallKind.MESH, (x_m, door_end_m), (x_m, end_y_m), 0.0, mesh_m),
    ]


def side_walls(court: CourtConfig) -> list[WallQuad]:
    """Return both sides; the doors sit in opposite halves, symmetric about the court's centre."""
    half_width_m = court.width_m / 2
    quads = []
    for x_m in (-half_width_m, half_width_m):
        quads += side_end(court, x_m, lambda distance_m: distance_m)
        quads += side_end(court, x_m, lambda distance_m: court.length_m - distance_m)
        quads += side_middle(court, x_m, door_on_near_half=x_m > 0)
    return quads


def wall_panels(quad: WallQuad, court: CourtConfig) -> list[WallQuad]:
    """Divide each wall at the court's regular post positions, preserving door edges."""
    start, end, top, _ = quad.corners
    axis = 0 if start[0] != end[0] else 1
    low, high = sorted((start[axis], end[axis]))
    origin = -court.width_m / 2 if axis == 0 else 0
    width = court.panel_width_m
    joints = [low]
    for index in range(floor((low - origin) / width) + 1, floor((high - origin) / width) + 1):
        coordinate = origin + index * width
        if coordinate < high:
            joints.append(coordinate)
    joints.append(high)
    points = [(value, start[1]) if axis == 0 else (start[0], value) for value in joints]
    return [
        wall_quad(quad.kind, first, second, start[2], top[2])
        for first, second in zip(points, points[1:], strict=False)
    ]


def court_geometry(court: CourtConfig) -> CourtGeometry:
    """Return the whole court to draw."""
    net = NetShape(court.net_y_m, court.width_m, court.net_centre_height_m, court.net_end_height_m)
    return CourtGeometry(
        court.width_m,
        court.length_m,
        floor_lines(court),
        net,
        [
            panel
            for quad in back_walls(court) + side_walls(court)
            for panel in wall_panels(quad, court)
        ],
        court.frame_width_m,
        court.wire_spacing_m,
        court.net_band_m,
    )
