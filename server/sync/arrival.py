from collections.abc import Iterable, Sequence

import numpy as np

from lib.contracts import CameraId, FrameHeader


class ArrivalClock:
    """Estimate camera offsets from the latest timestamp on the reference camera."""

    def __init__(self, camera_ids: Sequence[CameraId]):
        self.reference = min(camera_ids)
        self.reference_ns = None
        self.samples = {camera: [] for camera in camera_ids}

    def observe(self, header: FrameHeader):
        camera = header.camera_id
        if camera == self.reference:
            self.reference_ns = header.sensor_timestamp_ns
        if self.reference_ns is not None and camera in self.samples:
            self.samples[camera].append(self.reference_ns - header.sensor_timestamp_ns)

    def offsets_ns(self) -> dict[CameraId, int]:
        return {
            camera: int(np.median(samples)) if samples else 0
            for camera, samples in self.samples.items()
        }


def arrival_offsets_ns(
    headers: Iterable[FrameHeader], camera_ids: Sequence[CameraId]
) -> dict[CameraId, int]:
    clock = ArrivalClock(camera_ids)
    for header in headers:
        clock.observe(header)
    return clock.offsets_ns()
