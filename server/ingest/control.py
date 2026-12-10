"""Tell the camera nodes which exposure mode to run in (client/capture.py --control).

    calibrate: auto exposure, for a bright picture of a board held still
    game:      every setting pinned, short exposure, for judging serves

A Pi streams on one port and takes mode requests on the next (tcp://<pi>:5555 -> :5556), so the
server needs only the stream addresses it already has.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import zmq

MODES = ("game", "calibrate")
TIMEOUT_S = 2.0


def control_endpoint(stream: str) -> str:
    """tcp://<pi>:5555 -> tcp://<pi>:5556: the Pi's mode port is the one after its stream."""
    parts = urlsplit(stream)
    return f"{parts.scheme}://{parts.hostname}:{parts.port + 1}"


def ask(stream: str, mode: str | None = None, timeout_s: float = TIMEOUT_S) -> dict:
    """Send one mode request to the Pi behind `stream` (None only asks for the current mode).

    Returns the Pi's reply ({"camera_id", "mode"}) or {"error"}; always with "endpoint". A fresh
    socket per request, closed without lingering, so a Pi that never answers can't wedge the next.
    """
    socket = zmq.Context.instance().socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, round(timeout_s * 1000))
    socket.setsockopt(zmq.SNDTIMEO, round(timeout_s * 1000))
    endpoint = control_endpoint(stream)
    try:
        socket.connect(endpoint)
        socket.send(json.dumps({} if mode is None else {"mode": mode}).encode())
        reply = json.loads(socket.recv())
    except zmq.Again:
        reply = {"error": f"no answer from {endpoint}: is capture running with --control?"}
    finally:
        socket.close()
    return {"endpoint": stream, **reply}


def ask_all(streams: list[str], mode: str | None = None, timeout_s: float = TIMEOUT_S) -> list:
    """`ask` every Pi at once, so one that is down costs timeout_s in total, not per camera."""
    if not streams:
        return []
    with ThreadPoolExecutor(len(streams)) as pool:
        return list(pool.map(lambda stream: ask(stream, mode, timeout_s), streams))
