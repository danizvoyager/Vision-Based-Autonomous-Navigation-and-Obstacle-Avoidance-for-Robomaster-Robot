from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    from config import MAX_V
except ImportError:  # pragma: no cover - package fallback
    from ..config import MAX_V

try:
    from localization.pose_fusion import wrap_angle
except ImportError:  # pragma: no cover - package fallback
    from ..localization.pose_fusion import wrap_angle


@dataclass
class TrajectorySample:
    t_s: float
    s_m: float
    x: float
    y: float
    theta: float
    v: float
    w: float


def tracking_error_robot_frame(state, ref_state):
    x, y, theta = state
    xr, yr, tr = ref_state

    dx = xr - x
    dy = yr - y

    c = np.cos(theta)
    s = np.sin(theta)

    e_x = c * dx + s * dy
    e_y = -s * dx + c * dy
    e_theta = wrap_angle(tr - theta)

    return np.array([e_x, e_y, e_theta], dtype=np.float64)


def _as_path_points(path: Sequence[Sequence[float]]) -> List[np.ndarray]:
    pts: List[np.ndarray] = []
    for pt in path:
        arr = np.asarray(pt, dtype=np.float64).reshape(-1)
        if arr.size >= 2:
            pts.append(arr[:2].copy())
    return pts


def smooth_path(path: Sequence[Sequence[float]], passes: int = 2, blend: float = 0.35) -> List[Tuple[float, float]]:
    pts = _as_path_points(path)
    if len(pts) <= 2 or passes <= 0 or blend <= 0.0:
        return [(float(pt[0]), float(pt[1])) for pt in pts]

    blend = float(np.clip(blend, 0.0, 0.95))
    smoothed = [pt.copy() for pt in pts]
    for _ in range(int(passes)):
        updated = [smoothed[0].copy()]
        for idx in range(1, len(smoothed) - 1):
            neighbor_mean = 0.5 * (smoothed[idx - 1] + smoothed[idx + 1])
            updated.append((1.0 - blend) * smoothed[idx] + blend * neighbor_mean)
        updated.append(smoothed[-1].copy())
        smoothed = updated
    return [(float(pt[0]), float(pt[1])) for pt in smoothed]


def _path_heading(path_pts: List[np.ndarray], idx: int, fallback_heading: float = 0.0) -> float:
    if not path_pts:
        return float(fallback_heading)
    if len(path_pts) == 1:
        return float(fallback_heading)

    prev_idx = max(idx - 1, 0)
    next_idx = min(idx + 1, len(path_pts) - 1)
    heading_vec = path_pts[next_idx] - path_pts[prev_idx]
    if float(np.linalg.norm(heading_vec)) <= 1e-9:
        return float(fallback_heading)
    return float(np.arctan2(heading_vec[1], heading_vec[0]))


def _path_curvature(path_pts: List[np.ndarray], idx: int) -> float:
    if len(path_pts) < 3:
        return 0.0

    prev_idx = max(idx - 1, 0)
    next_idx = min(idx + 1, len(path_pts) - 1)
    if prev_idx == idx or next_idx == idx:
        return 0.0

    heading_prev = _path_heading(path_pts, prev_idx)
    heading_next = _path_heading(path_pts, next_idx)
    heading_delta = float(wrap_angle(heading_next - heading_prev))

    span = float(np.linalg.norm(path_pts[next_idx] - path_pts[prev_idx]))
    if span <= 1e-6:
        return 0.0
    return float(heading_delta / span)


def generate_timed_trajectory(
    path: Sequence[Sequence[float]],
    nominal_speed: float = MAX_V,
    fallback_heading: float = 0.0,
) -> List[TrajectorySample]:
    path_pts = _as_path_points(path)
    if not path_pts:
        return []

    speed = float(np.clip(nominal_speed, 0.0, MAX_V))
    timing_speed = max(speed, 0.02)
    samples: List[TrajectorySample] = []
    t_s = 0.0
    s_m = 0.0
    for idx, point in enumerate(path_pts):
        theta = _path_heading(path_pts, idx, fallback_heading=fallback_heading)
        curvature = _path_curvature(path_pts, idx)
        w = float(speed * curvature)
        samples.append(
            TrajectorySample(
                t_s=float(t_s),
                s_m=float(s_m),
                x=float(point[0]),
                y=float(point[1]),
                theta=float(theta),
                v=float(speed),
                w=float(w),
            )
        )
        if idx >= len(path_pts) - 1:
            continue
        seg_len = float(np.linalg.norm(path_pts[idx + 1] - point))
        s_m += seg_len
        t_s += seg_len / timing_speed
    return samples


def sample_trajectory_reference(
    current_pose: Sequence[float],
    trajectory: Sequence[TrajectorySample],
    lookahead_time_s: float = 0.2,
    fallback_heading: float = 0.0,
):
    pose = np.asarray(current_pose, dtype=np.float64).reshape(3)
    pose_xy = pose[:2]

    if not trajectory:
        ref_pose = np.array([pose[0], pose[1], float(fallback_heading)], dtype=np.float64)
        ref_u = np.array([0.0, 0.0], dtype=np.float64)
        meta = {"nearest_index": 0, "target_index": 0, "distance_to_ref": 0.0, "remaining_distance": 0.0}
        return ref_pose, ref_u, meta

    dists = [
        float(np.hypot(sample.x - pose_xy[0], sample.y - pose_xy[1]))
        for sample in trajectory
    ]
    nearest_idx = int(np.argmin(dists))
    target_time = float(trajectory[nearest_idx].t_s + max(lookahead_time_s, 0.0))
    target_idx = nearest_idx
    for idx in range(nearest_idx, len(trajectory)):
        target_idx = idx
        if trajectory[idx].t_s >= target_time:
            break

    target_sample = trajectory[target_idx]
    distance_to_ref = float(np.hypot(target_sample.x - pose_xy[0], target_sample.y - pose_xy[1]))
    remaining_distance = float(trajectory[-1].s_m - target_sample.s_m + distance_to_ref)

    ref_pose = np.array(
        [float(target_sample.x), float(target_sample.y), float(target_sample.theta)],
        dtype=np.float64,
    )
    ref_u = np.array([float(target_sample.v), float(target_sample.w)], dtype=np.float64)
    meta: Dict[str, float] = {
        "nearest_index": float(nearest_idx),
        "target_index": float(target_idx),
        "distance_to_ref": distance_to_ref,
        "remaining_distance": remaining_distance,
    }
    return ref_pose, ref_u, meta
