from collections.abc import Iterable, Sequence

import numpy as np

from lib.contracts import CameraId, FrameHeader


class ArrivalClock:
    """Camera offsets onto the reference camera's clock.

    From the Pis' chrony-synced clocks when every camera sends clock_offset_ns; otherwise
    estimated from the latest timestamp on the reference camera when each frame arrives,
    which is off by however much longer one camera's frames take to get here.
    """

    def __init__(self, camera_ids: Sequence[CameraId]):
        self.reference = min(camera_ids)
        self.reference_ns = None
        self.samples = {camera: [] for camera in camera_ids}
        self.clock_offsets_ns = {}

    def observe(self, header: FrameHeader):
        camera = header.camera_id
        if header.clock_offset_ns is not None:
            self.clock_offsets_ns[camera] = header.clock_offset_ns
        if camera == self.reference:
            self.reference_ns = header.sensor_timestamp_ns
        if self.reference_ns is not None and camera in self.samples:
            self.samples[camera].append(self.reference_ns - header.sensor_timestamp_ns)

    def offsets_ns(self) -> dict[CameraId, int]:
        if set(self.samples) <= set(self.clock_offsets_ns):
            reference_ns = self.clock_offsets_ns[self.reference]
            return {camera: self.clock_offsets_ns[camera] - reference_ns for camera in self.samples}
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
