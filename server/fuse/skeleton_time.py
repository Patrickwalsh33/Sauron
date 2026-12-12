from bisect import bisect_left
from collections.abc import Sequence

import numpy as np

from lib.contracts import Skeleton3D


def continuous_runs(
    skeletons: Sequence[Skeleton3D], max_frame_gap_ns: int
) -> list[list[Skeleton3D]]:
    """Return the skeletons split wherever consecutive ones are more than max_frame_gap_ns apart."""
    runs = []
    for skeleton in skeletons:
        if not runs or skeleton.t_ns - runs[-1][-1].t_ns > max_frame_gap_ns:
            runs.append([])
        runs[-1].append(skeleton)
    return runs


def smooth_run(skeletons: Sequence[Skeleton3D], window_frames: int) -> list[Skeleton3D]:
    """Return one run of consecutive skeletons with each joint averaged over a centred window."""
    smoothed = []
    for index, skeleton in enumerate(skeletons):
        # Narrow the window near the ends so it stays centred; a one-sided window lags motion.
        half_window = min(window_frames // 2, index, len(skeletons) - 1 - index)
        neighbours = skeletons[index - half_window : index + half_window + 1]
        joints = {
            joint: np.mean(
                [neighbour.joints[joint] for neighbour in neighbours if joint in neighbour.joints],
                axis=0,
            )
            for joint in skeleton.joints
        }
        smoothed.append(Skeleton3D(t_ns=skeleton.t_ns, joints=joints))
    return smoothed


def smooth_skeletons(
    skeletons: Sequence[Skeleton3D], window_frames: int, max_frame_gap_ns: int
) -> list[Skeleton3D]:
    """Return the skeletons smoothed over a centred window that never reaches across lost frames."""
    return [
        smoothed
        for run in continuous_runs(skeletons, max_frame_gap_ns)
        for smoothed in smooth_run(run, window_frames)
    ]


def skeleton_at(
    skeletons: Sequence[Skeleton3D], t_ns: int, max_frame_gap_ns: int
) -> Skeleton3D | None:
    """Return the skeleton linearly interpolated to t_ns, for example the contact time.

    None outside the clip, or where frames were lost (a gap over max_frame_gap_ns).
    """
    frame_times_ns = [skeleton.t_ns for skeleton in skeletons]
    after_index = bisect_left(frame_times_ns, t_ns)
    if after_index < len(frame_times_ns) and frame_times_ns[after_index] == t_ns:
        return skeletons[after_index]
    if after_index in (0, len(frame_times_ns)):
        return None
    before, after = skeletons[after_index - 1], skeletons[after_index]
    if after.t_ns - before.t_ns > max_frame_gap_ns:
        return None
    fraction = (t_ns - before.t_ns) / (after.t_ns - before.t_ns)
    joints = {
        joint: position_m + fraction * (after.joints[joint] - position_m)
        for joint, position_m in before.joints.items()
        if joint in after.joints
    }
    return Skeleton3D(t_ns=t_ns, joints=joints)
