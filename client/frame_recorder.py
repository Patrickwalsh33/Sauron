import collections
import json
import pathlib
import queue
import threading
import time

from lib.contracts import CameraId, FrameHeader
from lib.transport import pack

try:
    from picamera2.outputs import Output
except ImportError:
    Output = object


class FrameRecorder(Output):
    """Picamera2 output: writes H.264 and pairs each encoded frame with its request metadata.

    ponytail: pairs by order (FIFO). The Pi encoder emits frames in capture order with no
    B-frames. --check verifies it on real hardware: encoder_skew catches a slip mid-stream, and
    leftover metadata at the end catches a frame the encoder never emitted.

    Disk writes happen on a writer thread: an SD-card stall inside outputframe backs up the
    encoder until the camera runs out of buffers and drops frames (seen on the Pi, 2026-12-07).
    ponytail: the queue is unbounded (~1 MB/s of H.264), fine for stalls of seconds; a dead disk
    grows RAM until the process is stopped.

    Rolling recording (issue #6): the run is written as numbered segments <stem>_0001.h264/.jsonl,
    each starting on a keyframe so it decodes on its own. Past keep_segments the oldest is deleted,
    so the SD card holds the last few minutes whatever happens to the network.

    stem None: nothing is written. A streaming Pi keeps nothing on its SD card; the server
    records on the computer (runs that each kept their own last minutes filled a card, 2026-12-12).
    ponytail: no in-memory ring buffer; the segments on disk already hold the last minutes. Add one
    when the server learns to ask a Pi to resend the frames it missed.
    """

    def __init__(self, stem, camera_id, publisher=None, segment_frames=None, keep_segments=None):
        super().__init__()
        self.camera_id = camera_id
        # ZeroMQ PUB socket or None. Used only from the encoder thread (outputframe); PUB send
        # never blocks: past the high-water mark it drops, and the server sees the frame_number gap.
        self.publisher = publisher
        self.published = 0
        self.pending = collections.deque()  # filled by on_request in the camera thread
        self.stem = stem  # None: publish only, write nothing
        self.segment_frames = segment_frames  # None: one segment for the whole run
        self.keep_segments = keep_segments  # None: never delete
        self.segments = []  # stems of the segments still on disk, oldest first
        self.segment_count = 0
        self.segment_written = 0  # frames in the current segment
        self.h264 = self.meta = None
        if stem is not None:
            self._next_segment()
        self.frame_number = 0
        self.unmatched = 0
        self.sensor_ts = []
        self.durations = []
        self.encoder_ts = []
        self.max_backlog = 0  # deepest the write queue got; shows how long the disk stalled
        self.writes = queue.Queue()
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.writer.start()

    def on_request(self, request):
        """Picamera2 pre_callback: runs before the request is handed to the encoder."""
        m = request.get_metadata()
        self.pending.append((m["SensorTimestamp"], m["ExposureTime"], m["FrameDuration"]))

    def outputframe(self, frame, keyframe=True, timestamp=None, *args, **kwargs):
        if self.pending:
            sensor_ts, exposure_us, duration_us = self.pending.popleft()
            self.sensor_ts.append(sensor_ts)
            self.durations.append(duration_us)
            self.encoder_ts.append(timestamp)
        else:  # keep the video, flag the frame; --check fails on it
            sensor_ts = exposure_us = duration_us = None
            self.unmatched += 1
        line = {
            "camera_id": self.camera_id,
            "frame_number": self.frame_number,
            "sensor_timestamp_ns": sensor_ts,
            "exposure_us": exposure_us,
            "frame_duration_us": duration_us,
            "keyframe": keyframe,
            "size": len(frame),
        }
        payload = bytes(frame)  # copy: the encoder may reuse its buffer
        if self.publisher is not None and sensor_ts is not None:  # unmatched: no header to send
            header = FrameHeader(
                camera_id=CameraId(self.camera_id),
                frame_number=self.frame_number,
                sensor_timestamp_ns=sensor_ts,
                exposure_us=exposure_us,
                frame_duration_us=duration_us,
                clock_offset_ns=time.clock_gettime_ns(time.CLOCK_REALTIME)
                - time.clock_gettime_ns(time.CLOCK_MONOTONIC),
            )
            self.publisher.send_multipart(pack(header, payload))
            self.published += 1
        if self.stem is not None:
            self.writes.put((payload, line))
        self.max_backlog = max(self.max_backlog, self.writes.qsize())
        self.frame_number += 1

    def _next_segment(self):
        """Close the current segment, open the next and delete any past keep_segments."""
        if self.h264 is not None:
            self.h264.close()
            self.meta.close()
        self.segment_count += 1
        seg = f"{self.stem}_{self.segment_count:04d}"
        self.segments.append(seg)
        self.h264 = open(f"{seg}.h264", "wb")
        self.meta = open(f"{seg}.jsonl", "w")
        self.segment_written = 0
        while self.keep_segments and len(self.segments) > self.keep_segments:
            old = self.segments.pop(0)
            for suffix in (".h264", ".jsonl"):
                pathlib.Path(old + suffix).unlink(missing_ok=True)

    def _write_loop(self):
        while (item := self.writes.get()) is not None:
            frame, line = item
            full = self.segment_frames and self.segment_written >= self.segment_frames
            if full and line["keyframe"]:  # cut only at a keyframe: every segment decodes alone
                self._next_segment()
            self.h264.write(frame)
            self.meta.write(json.dumps(line) + "\n")
            self.segment_written += 1

    def stop(self):
        getattr(super(), "stop", lambda: None)()  # no base Output off the Pi (tests)
        self.writes.put(None)  # flush everything queued, then close
        self.writer.join()
        if self.h264 is not None:
            self.h264.close()
            self.meta.close()
