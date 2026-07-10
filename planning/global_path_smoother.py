from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from config import (
        GLOBAL_PATH_RESAMPLE_STEP_M,
        GLOBAL_PATH_SAFE_COST_THRESHOLD,
        GLOBAL_PATH_SHORTCUT_ENABLE,
        GLOBAL_PATH_SMOOTH_BLEND,
        GLOBAL_PATH_SMOOTH_ENABLE,
        GLOBAL_PATH_SMOOTH_PASSES,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        GLOBAL_PATH_RESAMPLE_STEP_M,
        GLOBAL_PATH_SAFE_COST_THRESHOLD,
        GLOBAL_PATH_SHORTCUT_ENABLE,
        GLOBAL_PATH_SMOOTH_BLEND,
        GLOBAL_PATH_SMOOTH_ENABLE,
        GLOBAL_PATH_SMOOTH_PASSES,
    )


Point2D = Tuple[float, float]


class GlobalPathSmoother:
    """
    Safe post-processor for D* reference paths.

    The smoother keeps the start/goal anchors, removes staircase-like turns
    with line-of-sight shortcutting, then applies conservative corner smoothing
    and resamples the result to a more uniform waypoint spacing for TEB.
    """

    def __init__(
        self,
        costmap,
        obstacle_threshold: float,
        enabled: bool = GLOBAL_PATH_SMOOTH_ENABLE,
        shortcut_enable: bool = GLOBAL_PATH_SHORTCUT_ENABLE,
        passes: int = GLOBAL_PATH_SMOOTH_PASSES,
        blend: float = GLOBAL_PATH_SMOOTH_BLEND,
        resample_step_m: float = GLOBAL_PATH_RESAMPLE_STEP_M,
        safe_cost_threshold: float = GLOBAL_PATH_SAFE_COST_THRESHOLD,
    ):
        self.costmap = costmap
        self.obstacle_threshold = float(obstacle_threshold)
        self.enabled = bool(enabled)
        self.shortcut_enable = bool(shortcut_enable)
        self.passes = int(max(passes, 0))
        self.blend = float(np.clip(blend, 0.0, 0.95))
        self.resample_step_m = float(max(resample_step_m, 1e-3))
        self.safe_cost_threshold = float(
            min(max(safe_cost_threshold, 0.0), self.obstacle_threshold)
        )

    def _as_points(self, path: Sequence[Sequence[float]]) -> List[np.ndarray]:
        pts: List[np.ndarray] = []
        for pt in path:
            arr = np.asarray(pt, dtype=np.float64).reshape(-1)
            if arr.size >= 2:
                pts.append(arr[:2].copy())
        return pts

    def _point_is_safe(self, point_xy: np.ndarray) -> bool:
        row, col = self.costmap.world_to_grid(float(point_xy[0]), float(point_xy[1]))
        if not self.costmap.in_bounds(row, col):
            return False
        return float(self.costmap.grid[row, col]) < self.safe_cost_threshold

    def _segment_is_safe(self, start_xy: np.ndarray, end_xy: np.ndarray) -> bool:
        segment = np.asarray(end_xy, dtype=np.float64) - np.asarray(start_xy, dtype=np.float64)
        length = float(np.linalg.norm(segment))
        if length <= 1e-9:
            return self._point_is_safe(np.asarray(start_xy, dtype=np.float64))

        resolution = float(self.costmap.bounds.resolution_m)
        sample_step = max(min(self.resample_step_m * 0.5, resolution), resolution * 0.5)
        sample_count = max(int(np.ceil(length / sample_step)), 1)
        for alpha in np.linspace(0.0, 1.0, sample_count + 1):
            point = (1.0 - alpha) * np.asarray(start_xy, dtype=np.float64) + alpha * np.asarray(end_xy, dtype=np.float64)
            if not self._point_is_safe(point):
                return False
        return True

    def _shortcut_path(self, path_pts: List[np.ndarray]) -> List[np.ndarray]:
        if len(path_pts) <= 2:
            return [pt.copy() for pt in path_pts]

        short_path: List[np.ndarray] = [path_pts[0].copy()]
        anchor_idx = 0
        last_idx = len(path_pts) - 1
        while anchor_idx < last_idx:
            next_idx = anchor_idx + 1
            for candidate_idx in range(last_idx, anchor_idx, -1):
                if self._segment_is_safe(path_pts[anchor_idx], path_pts[candidate_idx]):
                    next_idx = candidate_idx
                    break
            short_path.append(path_pts[next_idx].copy())
            anchor_idx = next_idx
        return short_path

    def _smooth_once(self, path_pts: List[np.ndarray]) -> List[np.ndarray]:
        if len(path_pts) <= 2:
            return [pt.copy() for pt in path_pts]

        updated: List[np.ndarray] = [path_pts[0].copy()]
        for idx in range(1, len(path_pts) - 1):
            candidate = (1.0 - self.blend) * path_pts[idx] + self.blend * 0.5 * (
                path_pts[idx - 1] + path_pts[idx + 1]
            )
            if (
                self._point_is_safe(candidate)
                and self._segment_is_safe(updated[-1], candidate)
                and self._segment_is_safe(candidate, path_pts[idx + 1])
            ):
                updated.append(candidate)
            else:
                updated.append(path_pts[idx].copy())
        updated.append(path_pts[-1].copy())
        return updated

    def _resample(self, path_pts: List[np.ndarray]) -> List[np.ndarray]:
        if len(path_pts) <= 2:
            return [pt.copy() for pt in path_pts]

        arc = [0.0]
        for idx in range(1, len(path_pts)):
            arc.append(arc[-1] + float(np.linalg.norm(path_pts[idx] - path_pts[idx - 1])))
        total = arc[-1]
        if total <= 1e-9:
            return [path_pts[0].copy(), path_pts[-1].copy()]

        sample_count = max(int(np.ceil(total / self.resample_step_m)), 1) + 1
        resampled: List[np.ndarray] = []
        targets = np.linspace(0.0, total, sample_count)
        seg_idx = 0
        for target in targets:
            while seg_idx < len(arc) - 2 and arc[seg_idx + 1] < target:
                seg_idx += 1
            a0, a1 = arc[seg_idx], arc[seg_idx + 1]
            p0, p1 = path_pts[seg_idx], path_pts[seg_idx + 1]
            alpha = 0.0 if a1 <= a0 else (target - a0) / (a1 - a0)
            point = (1.0 - alpha) * p0 + alpha * p1
            resampled.append(point)
        return resampled

    def smooth(
        self,
        path: Sequence[Sequence[float]],
        start_xy: Optional[Sequence[float]] = None,
        goal_xy: Optional[Sequence[float]] = None,
    ) -> List[Point2D]:
        path_pts = self._as_points(path)
        if not path_pts:
            return []

        if start_xy is not None:
            path_pts[0] = np.asarray(start_xy, dtype=np.float64).reshape(2)
        if goal_xy is not None:
            path_pts[-1] = np.asarray(goal_xy, dtype=np.float64).reshape(2)

        if len(path_pts) <= 2 or not self.enabled:
            return [(float(pt[0]), float(pt[1])) for pt in path_pts]

        smoothed = [pt.copy() for pt in path_pts]
        if self.shortcut_enable:
            smoothed = self._shortcut_path(smoothed)
        for _ in range(self.passes):
            smoothed = self._smooth_once(smoothed)
        smoothed = self._resample(smoothed)

        if start_xy is not None:
            smoothed[0] = np.asarray(start_xy, dtype=np.float64).reshape(2)
        if goal_xy is not None:
            smoothed[-1] = np.asarray(goal_xy, dtype=np.float64).reshape(2)
        return [(float(pt[0]), float(pt[1])) for pt in smoothed]
