"""One camera's receiving and H.264 decoding in a process of its own.

In the server's process, decoding queued for Python's one lock (the GIL) behind the live ball
detector, the skeleton and every screen's JPEGs: with Ready on, the server fell seconds behind
the cameras and skipped frames, so the serve state machine saw too few sightings (2026-12-13).
Here decoding has a core to itself.

Pictures come back through a ring of shared-memory slots (a 1296 x 972 picture is 3.8 MB, too
much to pickle 92 times a second); raw messages come back too, so a serve can be recorded. The
queue holds fewer items than the ring has slots, so a slot is never rewritten before it is read.
"""

import multiprocessing
import sys
import threading
from collections.abc import Callable
from multiprocessing import shared_memory

import numpy as np

from lib.contracts import Frame, FrameHeader, FrameMessage

RING_SLOTS = 16
QUEUE_ITEMS = RING_SLOTS // 2  # messages and pictures waiting for the server; fewer than slots


def new_ring(size: int) -> shared_memory.SharedMemory:
    """A shared-memory block the server's side owns. Python 3.13+ can leave it out of this
    process's resource tracker, which would remove it when the process ends; older can't."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(create=True, size=size, track=False)
    return shared_memory.SharedMemory(create=True, size=size)


def decode_forever(source: str, out) -> None:
    """In the child: receive `source`, skip stale frames, decode; send everything to `out`."""
    from server.ingest.feeds import fresh  # in the child only: feeds imports this module
    from server.ingest.ingest import ingest, live
    from server.ingest.receiver import subscribe

    ring, shape, slot = None, None, 0

    def forwarded(messages):
        for message in messages:
            out.put(("message", message.header.as_dict(), message.payload))
            yield message

    for frame in ingest(forwarded(fresh(live(subscribe([source]))))):
        if frame.image.shape != shape:  # first picture, or the camera changed size
            shape = frame.image.shape
            size = RING_SLOTS * frame.image.nbytes
            ring = new_ring(size)
            out.put(("ring", ring.name, shape))
        slots = np.ndarray((RING_SLOTS, *shape), np.uint8, buffer=ring.buf)
        slots[slot] = frame.image
        out.put(("frame", frame.header.as_dict(), slot))
        slot = (slot + 1) % RING_SLOTS


def start(
    source: str, on_frame: Callable[[Frame], None], on_message: Callable[[FrameMessage], None]
) -> multiprocessing.Process:
    """Decode `source` in its own process; call on_message for every raw message and on_frame for
    every picture, from a thread here. The process ends with the server."""
    context = multiprocessing.get_context("spawn")  # no fork: the server has threads
    out = context.Queue(maxsize=QUEUE_ITEMS)
    process = context.Process(target=decode_forever, args=(source, out), daemon=True)
    process.start()

    def read():
        slots = None
        while True:
            kind, first, second = out.get()
            if kind == "ring":  # attached here, so it is removed when the server ends
                ring = shared_memory.SharedMemory(name=first)
                slots = np.ndarray((RING_SLOTS, *second), np.uint8, buffer=ring.buf)
            elif kind == "message":
                on_message(FrameMessage(FrameHeader.from_dict(first), second))
            elif slots is not None:
                on_frame(Frame(FrameHeader.from_dict(first), slots[second].copy()))

    threading.Thread(target=read, daemon=True).start()
    return process
