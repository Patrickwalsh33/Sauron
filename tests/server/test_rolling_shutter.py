"""#72: per-row detection times undo the rolling shutter in the ballistic fit.

The OV5647 reads rows top to bottom ~21 us apart, so a ball at row v is seen v * line_time after
the frame's first-row time. Here each camera sees the true ball where it really is when its row
is exposed, and the fit is run twice: once with every detection stamped with its frame's
first-row time, once with its own row's time.
"""

import unittest

import numpy as np

from lib.ballistics import position_at
from lib.camera import planned_cameras
from lib.config import BallFitSettings
from lib.contracts import BallDetection2D, CameraId, FrameHeader, SegmentKind
from lib.geometry import project
from server.fuse.ballistic_fit import fit_ballistic_segment
from server.sync.sync import FrameClock, detection_time_ns
from tests.generators.synthetic_serve import (
    CaptureSettings,
    ServeScenario,
    frame_times_ns,
    make_synthetic_serve,
)

LINE_TIME_NS = 21_000  # config/sync.yaml placeholder; the real value is measured in #72
CAPTURE = CaptureSettings()
CAMERAS = planned_cameras()
PROJECTIONS = {camera_id: camera.projection_matrix for camera_id, camera in CAMERAS.items()}
OFFSET_FRAMES = {CameraId.SIDE_LEFT: 0.0, CameraId.SIDE_RIGHT: CAPTURE.second_camera_offset_frames}
FIT_SETTINGS = BallFitSettings(max_reprojection_error_px=8.0)
SEEDS = range(20)
CHECK_AFTER_START_NS = 50_000_000  # compare positions 50 ms into the segment


def seen_at_ns(segment, projection, first_row_ns):
    """Return when the camera's rolling shutter actually exposes the ball's row in this frame.

    The row depends on the time and the time on the row, so iterate; it settles in a few steps.
    """
    t_ns = first_row_ns
    for _ in range(6):
        row = project(projection, position_at(segment, t_ns))[1]
        t_ns = first_row_ns + round(row * LINE_TIME_NS)
    return t_ns


def rolling_shutter_detections(segment, stamp_by_row, seed):
    """Return noisy detections of the segment; t_ns is per-row or the frame's first-row time."""
    random_generator = np.random.default_rng(seed)
    detections = []
    for camera_id, camera in CAMERAS.items():
        projection = PROJECTIONS[camera_id]
        first_rows = frame_times_ns(
            segment.t_start_ns, segment.t_end_ns, CAPTURE, OFFSET_FRAMES[camera_id]
        )
        for first_row_ns in first_rows:
            t_ns = seen_at_ns(segment, projection, first_row_ns)
            if t_ns > segment.t_end_ns:
                continue
            u, v = project(projection, position_at(segment, t_ns))
            if not (0 <= u < camera.image_width_px and 0 <= v < camera.image_height_px):
                continue
            noise = random_generator.normal(0.0, CAPTURE.pixel_noise_sd_px, size=2)
            stamp = t_ns if stamp_by_row else first_row_ns
            detections.append(
                BallDetection2D(camera_id, stamp, (u + noise[0], v + noise[1]), 1.0, None)
            )
    return detections


def rms_position_error_m(kind, stamp_by_row):
    """Return the root mean square fitted-position error over SEEDS for one segment kind."""
    serve = make_synthetic_serve(ServeScenario(), CAPTURE)
    (segment,) = [candidate for candidate in serve.segments if candidate.kind is kind]
    check_ns = segment.t_start_ns + CHECK_AFTER_START_NS
    errors = []
    for seed in SEEDS:
        detections = rolling_shutter_detections(segment, stamp_by_row, seed)
        fit = fit_ballistic_segment(kind, detections, PROJECTIONS, FIT_SETTINGS)
        errors.append(position_at(fit.segment, check_ns) - position_at(segment, check_ns))
    return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1))))


class RollingShutterFitTest(unittest.TestCase):
    def test_per_row_times_bring_the_fit_within_a_centimetre(self):
        for kind in (SegmentKind.DROP, SegmentKind.POST_BOUNCE):
            with self.subTest(segment=kind):
                first_row = rms_position_error_m(kind, stamp_by_row=False)
                by_row = rms_position_error_m(kind, stamp_by_row=True)
                self.assertGreater(first_row, 0.02)  # the problem is real: several cm
                self.assertLess(by_row, 0.01)
                self.assertLess(by_row, first_row / 3)


class DetectionTimeTest(unittest.TestCase):
    def test_the_clock_used_by_the_detectors_matches_detection_time(self):
        header = FrameHeader(CameraId.SIDE_RIGHT, 0, 10_000_000, 1993, 21733)
        clock = FrameClock({CameraId.SIDE_RIGHT: 4_000}, LINE_TIME_NS, {CameraId.SIDE_RIGHT: -7})
        self.assertEqual(
            clock.time_ns(header, 700.0), detection_time_ns(header, 700.0, 4_000, LINE_TIME_NS, -7)
        )


if __name__ == "__main__":
    unittest.main()
