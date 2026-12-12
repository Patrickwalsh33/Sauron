"""The camera position page: walk in front of both cameras, check the proposed layout, save it.

Start (with the walker's height) collects the walker's joints from both cameras at the same
moments. Once there are enough, the layout is solved and proposed; nothing is written until the
person says it looks right (accept). Accept rewrites the pose in config/cameras/<camera>.yaml and
keeps the lens.
"""

import pathlib
import threading
import time

import numpy as np
import yaml

from lib.config import CameraConfig, read_yaml
from lib.contracts import CameraId
from lib.serialisation import to_plain_value
from server.calib.body_position import BodyPair, PositionResult, solve_positions
from server.ingest.feeds import CameraFeeds
from server.publish.live_pose import camera_pose

PAIRS_NEEDED = 120  # about 20 s of walking at the skeleton model's pace
MIN_JOINTS_EACH = 12  # of 17: a body mostly in view of both cameras
CAMERA_IDS = {"left": CameraId.SIDE_LEFT, "right": CameraId.SIDE_RIGHT}
WALK_NOTE = "from a body walk"


def read_pose_note(path) -> str:
    """The "# pose: ..." comment of a camera file, or "" without one (or without the file)."""
    if not path.exists():  # no lens calibration yet
        return ""
    for line in path.read_text().splitlines():
        if line.startswith("# pose:"):
            return line.removeprefix("# pose:").strip()
    return ""


class PositionSession:
    """idle -> walking -> proposed -> saved; a failure goes back to idle with its reason."""

    def __init__(self, feeds: CameraFeeds, cameras_dir):
        self.feeds, self.cameras_dir = feeds, pathlib.Path(cameras_dir)
        self.state, self.message = "idle", ""
        self.pairs: list[BodyPair] = []
        self.seen = {"left": False, "right": False}
        self.height_m: float | None = None
        self.result: PositionResult | None = None

    def act(self, action: str, height_cm=None) -> None:
        """Press a button: start (needs height_cm), accept or reset."""
        if action == "start":
            if not isinstance(height_cm, (int, float)) or not 100 <= height_cm <= 230:
                self.message = "Type the walker's height in cm first"
                return
            self.height_m, self.pairs, self.result = height_cm / 100, [], None
            self.state, self.message = "walking", ""
            threading.Thread(target=self.collect, daemon=True).start()
        elif action == "accept" and self.state == "proposed":
            self.save()
            self.state, self.message = "saved", ""
        elif action == "reset":
            self.state, self.message = "idle", ""

    def collect(self) -> None:
        """Pair the walker's joints from both cameras until there are enough, then solve."""
        while self.state == "walking" and len(self.pairs) < PAIRS_NEEDED:
            found = {side: self.joints(side) for side in CAMERA_IDS}
            self.seen = {side: joints is not None for side, joints in found.items()}
            if all(self.seen.values()):
                (left_px, left_scores), (right_px, right_scores) = found["left"], found["right"]
                self.pairs.append(BodyPair(left_px, left_scores, right_px, right_scores))
        if self.state == "walking":
            self.solve()

    def joints(self, side):
        """The walker's joints in the camera's newest frame, if most of the body is seen."""
        frames = self.feeds.latest_frames(side, 1)
        if not frames:
            time.sleep(0.1)
            return None
        found = camera_pose(side).estimate(frames[-1].image)
        if found is None or (found[1] >= 0.5).sum() < MIN_JOINTS_EACH:
            return None
        return found

    def solve(self) -> None:
        cameras = {side: self.camera(side) for side in CAMERA_IDS}
        try:
            self.result = solve_positions(
                self.pairs, cameras["left"], cameras["right"], self.height_m
            )
            self.state = "proposed"
        except ValueError as error:
            self.state, self.message = "idle", str(error)

    def camera(self, side) -> CameraConfig:
        return CameraConfig.from_dict(read_yaml(self.path(side)))

    def path(self, side):
        return self.cameras_dir / f"{CAMERA_IDS[side].value}.yaml"

    def save(self) -> None:
        """Write the accepted poses, keeping each camera's lens and its lens comment line."""
        note = f"{WALK_NOTE} {time.strftime('%Y-%m-%d')}, fit {self.result.error_px:.1f} px"
        for side, pose in (("left", self.result.left), ("right", self.result.right)):
            path = self.path(side)
            lens_line = path.read_text().splitlines()[0]
            camera = CameraConfig.from_dict(read_yaml(path))
            fields = {
                **camera.as_dict(),
                "rotation_matrix": pose.rotation,
                "translation_m": pose.translation_m,
            }
            body = yaml.safe_dump(to_plain_value(fields), sort_keys=False, default_flow_style=None)
            path.write_text(f"{lens_line}\n# pose: {note}\n{body}")

    def snapshot(self) -> dict:
        """GET /calibration's "position": the state, live sightings and any proposed layout."""
        return {
            "state": self.state,
            "message": self.message,
            "pairs": len(self.pairs),
            "pairs_needed": PAIRS_NEEDED,
            "seen": self.seen,
            "proposal": proposal(self.result) if self.result else None,
            "calibrated": self.saved_note(),
        }

    def saved_note(self) -> str | None:
        """The pose note when both cameras have a walked position on disk, else None."""
        notes = [read_pose_note(self.path(side)) for side in CAMERA_IDS]
        if all(note.startswith(WALK_NOTE) for note in notes):
            return notes[0].removeprefix(WALK_NOTE).strip()
        return None


def proposal(result: PositionResult) -> dict:
    """The layout in words a person can check with a tape: heights, distance apart, top view."""
    cameras = {"left": result.left, "right": result.right}
    centres = {side: pose.centre_m for side, pose in cameras.items()}
    return {
        "heights_m": {side: round(float(centre[2]), 2) for side, centre in centres.items()},
        "apart_m": round(float(np.linalg.norm(centres["left"] - centres["right"])), 2),
        "error_px": round(result.error_px, 1),
        "top_view": {  # floor x, y of each camera and its facing direction; the walker is at 0, 0
            side: {
                "x": float(centres[side][0]),
                "y": float(centres[side][1]),
                "facing_x": float(pose.rotation[2][0]),
                "facing_y": float(pose.rotation[2][1]),
            }
            for side, pose in cameras.items()
        },
    }
