import pathlib
import struct
import zlib

import cv2

from lib.config import CONFIG_DIR, read_yaml


def load_settings(path=CONFIG_DIR / "calibration.yaml"):
    return read_yaml(path)


def make_board(board_cfg):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board_cfg["dictionary"]))
    return cv2.aruco.CharucoBoard(
        tuple(board_cfg["squares"]), board_cfg["square_m"], board_cfg["marker_m"], dictionary
    )


def print_board(board_cfg, path, dpi=300):
    """Write a PNG of the board at `dpi`, sized so 100 % print scale gives square_m squares."""
    board = make_board(board_cfg)
    px_per_m = dpi / 0.0254
    columns, rows = board_cfg["squares"]
    margin = int(0.01 * px_per_m)
    size = (
        round(columns * board_cfg["square_m"] * px_per_m) + 2 * margin,
        round(rows * board_cfg["square_m"] * px_per_m) + 2 * margin,
    )
    _, png = cv2.imencode(".png", board.generateImage(size, marginSize=margin))
    pathlib.Path(path).write_bytes(with_dpi(png.tobytes(), dpi))


def with_dpi(png: bytes, dpi: int) -> bytes:
    """Add a pHYs chunk so "print at actual size" uses `dpi` (OpenCV writes none: 72 dpi)."""
    px_per_m = round(dpi / 0.0254)
    data = b"pHYs" + struct.pack(">IIB", px_per_m, px_per_m, 1)
    chunk = struct.pack(">I", 9) + data + struct.pack(">I", zlib.crc32(data))
    end_of_header = 8 + 25  # signature, then the IHDR chunk
    return png[:end_of_header] + chunk + png[end_of_header:]


def detect(detector, board, image):
    """(object points N x 3, image points N x 2) for the board's visible inner corners."""
    corners, ids, _, _ = detector.detectBoard(image)
    if ids is None or len(ids) < 4:
        return None
    object_points, image_points = board.matchImagePoints(corners, ids)
    return ids.ravel(), object_points.reshape(-1, 3), image_points.reshape(-1, 2)
