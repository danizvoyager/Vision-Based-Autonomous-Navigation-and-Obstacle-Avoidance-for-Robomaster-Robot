from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    from config import (
        FOOTPRINT_MODEL_TYPE,
        FOOTPRINT_VERTICES,
        MAX_W,
        MAX_V,
        TEB_CLEARANCE_M,
        TEB_DT_REF_S,
        TEB_DYNAMIC_OBSTACLE_INFLATION_DIST_M,
        TEB_GLOBAL_PLAN_VIAPOINT_SEP_M,
        TEB_HORIZON_M,
        TEB_LOOKAHEAD_INDEX,
        TEB_MAX_GLOBAL_PLAN_LOOKAHEAD_DIST_M,
        TEB_MAX_ITERS,
        TEB_MAX_SAMPLES,
        TEB_MAX_SHIFT_M,
        TEB_MIN_OBSTACLE_DIST_M,
        TEB_MIN_SAMPLES,
        TEB_NUM_SAMPLES,
        TEB_REPULSION_GAIN,
        TEB_SMOOTHING_BLEND,
        TEB_SMOOTHING_PASSES,
        TEB_TARGET_SPEED_MPS,
        TEB_TURN_GAIN,
        TEB_WEIGHT_DYNAMIC_OBSTACLE,
        TEB_WEIGHT_OBSTACLE,
        TEB_WEIGHT_VIAPOINT,
    )
    from localization.pose_fusion import wrap_angle
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        FOOTPRINT_MODEL_TYPE,
        FOOTPRINT_VERTICES,
        MAX_W,
        MAX_V,
        TEB_CLEARANCE_M,
        TEB_DT_REF_S,
        TEB_DYNAMIC_OBSTACLE_INFLATION_DIST_M,
        TEB_GLOBAL_PLAN_VIAPOINT_SEP_M,
        TEB_HORIZON_M,
        TEB_LOOKAHEAD_INDEX,
        TEB_MAX_GLOBAL_PLAN_LOOKAHEAD_DIST_M,
        TEB_MAX_ITERS,
        TEB_MAX_SAMPLES,
        TEB_MAX_SHIFT_M,
        TEB_MIN_OBSTACLE_DIST_M,
        TEB_MIN_SAMPLES,
        TEB_NUM_SAMPLES,
        TEB_REPULSION_GAIN,
        TEB_SMOOTHING_BLEND,
        TEB_SMOOTHING_PASSES,
        TEB_TARGET_SPEED_MPS,
        TEB_TURN_GAIN,
        TEB_WEIGHT_DYNAMIC_OBSTACLE,
        TEB_WEIGHT_OBSTACLE,
        TEB_WEIGHT_VIAPOINT,
    )
    from ..localization.pose_fusion import wrap_angle
from .trajectory_utils import smooth_path


Obstacle = Dict[str, float]
Point2D = Tuple[float, float]


@dataclass
class TEBPlan:
    local_path: List[Point2D]
    local_goal_xy: np.ndarray
    desired_heading: float
    v_ref: float
    w_ref: float
    min_clearance_m: float
    feasible: bool


class TEBLocalPlanner:
    """
    Lightweight TEB-style local planner that deforms a short path band around
    nearby obstacles and produces a local goal for the existing tracker.
    """

    def __init__(
        self,
        horizon_m: float = TEB_HORIZON_M,
        num_samples: int = TEB_NUM_SAMPLES,
        lookahead_index: int = TEB_LOOKAHEAD_INDEX,
    ):
        self.horizon_m = float(horizon_m)
        self.num_samples = int(num_samples)
        self.lookahead_index = int(lookahead_index)
        self.dt_ref_s = float(TEB_DT_REF_S)
        self.min_samples = int(TEB_MIN_SAMPLES)
        self.max_samples = int(TEB_MAX_SAMPLES)
        self.footprint_model_type = FOOTPRINT_MODEL_TYPE
        self.footprint_vertices = np.asarray(FOOTPRINT_VERTICES, dtype=np.float64)

    def _as_points(self, path: Sequence[Sequence[float]]) -> List[np.ndarray]:
        pts: List[np.ndarray] = []
        for pt in path:
            arr = np.asarray(pt, dtype=np.float64).reshape(-1)
            if arr.size >= 2:
                pts.append(arr[:2].copy())
        return pts

    def _sample_count(self, path_length_m: float) -> int:
        nominal_spacing = max(TEB_TARGET_SPEED_MPS * self.dt_ref_s, TEB_GLOBAL_PLAN_VIAPOINT_SEP_M * 0.6, 0.05)
        count = int(round(path_length_m / nominal_spacing)) + 1
        return int(np.clip(count, self.min_samples, self.max_samples))

    def _straight_reference(self, pose_xy: np.ndarray, goal_xy: np.ndarray, sample_count: int) -> List[np.ndarray]:
        line = []
        for alpha in np.linspace(0.0, 1.0, sample_count):
            line.append((1.0 - alpha) * pose_xy + alpha * goal_xy)
        return line

    def _truncate_path(self, pose_xy: np.ndarray, path_pts: List[np.ndarray]) -> List[np.ndarray]:
        if not path_pts:
            return [pose_xy.copy()]

        dists = [float(np.linalg.norm(pt - pose_xy)) for pt in path_pts]
        start_idx = int(np.argmin(dists))
        truncated = [pose_xy.copy()]
        travelled = 0.0
        horizon_limit = min(self.horizon_m, TEB_MAX_GLOBAL_PLAN_LOOKAHEAD_DIST_M)
        prev = pose_xy.copy()
        for pt in path_pts[start_idx:]:
            seg = float(np.linalg.norm(pt - prev))
            if seg <= 1e-6:
                continue
            travelled += seg
            truncated.append(pt.copy())
            prev = pt
            if travelled >= horizon_limit:
                break
        if len(truncated) < 2:
            truncated.append(path_pts[-1].copy())
        return truncated

    def _resample(self, pts: List[np.ndarray], sample_count: int) -> List[np.ndarray]:
        if len(pts) < 2:
            return pts
        arc = [0.0]
        for idx in range(1, len(pts)):
            arc.append(arc[-1] + float(np.linalg.norm(pts[idx] - pts[idx - 1])))
        total = arc[-1]
        if total <= 1e-6:
            return [pts[0].copy() for _ in range(sample_count)]

        samples = []
        targets = np.linspace(0.0, total, sample_count)
        seg_idx = 0
        for target in targets:
            while seg_idx < len(arc) - 2 and arc[seg_idx + 1] < target:
                seg_idx += 1
            a0, a1 = arc[seg_idx], arc[seg_idx + 1]
            p0, p1 = pts[seg_idx], pts[seg_idx + 1]
            alpha = 0.0 if a1 <= a0 else (target - a0) / (a1 - a0)
            samples.append((1.0 - alpha) * p0 + alpha * p1)
        return samples

    def _heading_at_index(self, band: List[np.ndarray], idx: int) -> float:
        prev_idx = max(idx - 1, 0)
        next_idx = min(idx + 1, len(band) - 1)
        heading_vec = band[next_idx] - band[prev_idx]
        return float(math.atan2(heading_vec[1], heading_vec[0]))

    def _transform_footprint(self, center: np.ndarray, yaw: float) -> np.ndarray:
        c = math.cos(yaw)
        s = math.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return (self.footprint_vertices @ rot.T) + center.reshape(1, 2)

    @staticmethod
    def _point_to_segment_distance(point: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
        seg = seg_b - seg_a
        denom = float(np.dot(seg, seg))
        if denom <= 1e-12:
            return float(np.linalg.norm(point - seg_a))
        alpha = float(np.clip(np.dot(point - seg_a, seg) / denom, 0.0, 1.0))
        proj = seg_a + alpha * seg
        return float(np.linalg.norm(point - proj))

    @staticmethod
    def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
        inside = False
        x, y = float(point[0]), float(point[1])
        n = int(len(polygon))
        for idx in range(n):
            x1, y1 = polygon[idx]
            x2, y2 = polygon[(idx + 1) % n]
            if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / max(y2 - y1, 1e-12) + x1):
                inside = not inside
        return inside

    def _signed_distance_to_polygon(self, point: np.ndarray, polygon: np.ndarray) -> float:
        min_dist = min(
            self._point_to_segment_distance(point, polygon[idx], polygon[(idx + 1) % len(polygon)])
            for idx in range(len(polygon))
        )
        return -min_dist if self._point_in_polygon(point, polygon) else min_dist

    def _required_clearance(self, obstacle: Obstacle) -> float:
        risk_weight = float(obstacle.get("risk_weight", 1.0))
        if bool(obstacle.get("dynamic", False)):
            return float(TEB_DYNAMIC_OBSTACLE_INFLATION_DIST_M + 0.10 * risk_weight)
        return float(TEB_MIN_OBSTACLE_DIST_M + 0.05 * risk_weight)

    def _obstacle_weight_scale(self, obstacle: Obstacle) -> float:
        base_weight = TEB_WEIGHT_DYNAMIC_OBSTACLE if bool(obstacle.get("dynamic", False)) else TEB_WEIGHT_OBSTACLE
        risk_weight = float(obstacle.get("risk_weight", 1.0))
        return float(max((base_weight / max(TEB_WEIGHT_OBSTACLE, 1e-6)) * max(risk_weight, 0.25), 0.25))

    def _obstacle_clearance(self, point: np.ndarray, yaw: float, obstacle: Obstacle) -> float:
        center = np.array([float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))], dtype=np.float64)
        obstacle_radius = float(obstacle.get("r", obstacle.get("field_r", 0.10)))
        if self.footprint_model_type == "polygon" and len(self.footprint_vertices) >= 3:
            polygon = self._transform_footprint(point, yaw)
            return float(self._signed_distance_to_polygon(center, polygon) - obstacle_radius)
        return float(np.linalg.norm(point - center) - obstacle_radius - TEB_CLEARANCE_M)

    def _band_clearance(self, band: List[np.ndarray], obstacles: Sequence[Obstacle]) -> float:
        if not obstacles:
            return float("inf")
        best = float("inf")
        for idx, point in enumerate(band):
            yaw = self._heading_at_index(band, idx)
            for obstacle in obstacles:
                best = min(best, self._obstacle_clearance(point, yaw, obstacle))
        return best

    def _deform_band(self, band: List[np.ndarray], obstacles: Sequence[Obstacle]) -> List[np.ndarray]:
        if len(band) <= 2 or not obstacles:
            return band

        deformed = [pt.copy() for pt in band]
        for _ in range(TEB_MAX_ITERS):
            for idx in range(1, len(deformed) - 1):
                point = deformed[idx]
                tangent = deformed[idx + 1] - deformed[idx - 1]
                tangent_norm = float(np.linalg.norm(tangent))
                if tangent_norm <= 1e-6:
                    tangent = np.array([1.0, 0.0], dtype=np.float64)
                else:
                    tangent /= tangent_norm
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

                total_shift = np.zeros(2, dtype=np.float64)
                for obstacle in obstacles:
                    center = np.array([float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))], dtype=np.float64)
                    influence_r = float(obstacle.get("influence_r", obstacle.get("r_eff", obstacle.get("r", 0.10))))
                    vec = point - center
                    dist = float(np.linalg.norm(vec))
                    if dist <= 1e-6 or dist > influence_r:
                        continue
                    yaw = self._heading_at_index(deformed, idx)
                    clearance = self._obstacle_clearance(point, yaw, obstacle)
                    required_clearance = self._required_clearance(obstacle)
                    if clearance >= required_clearance:
                        continue
                    side_sign = 1.0 if float(np.dot(vec, normal)) >= 0.0 else -1.0
                    weight = (required_clearance - clearance) / max(influence_r, 1e-6)
                    weight *= self._obstacle_weight_scale(obstacle)
                    total_shift += side_sign * normal * (TEB_REPULSION_GAIN * weight)

                shift_norm = float(np.linalg.norm(total_shift))
                if shift_norm > TEB_MAX_SHIFT_M:
                    total_shift *= TEB_MAX_SHIFT_M / shift_norm
                total_shift *= 1.0 / (1.0 + 0.1 * max(TEB_WEIGHT_VIAPOINT, 0.0))
                deformed[idx] = point + total_shift
        return deformed

    def _smooth_band(self, band: List[np.ndarray]) -> List[np.ndarray]:
        smoothed = smooth_path(
            [(float(pt[0]), float(pt[1])) for pt in band],
            passes=TEB_SMOOTHING_PASSES,
            blend=TEB_SMOOTHING_BLEND,
        )
        return [np.asarray(pt, dtype=np.float64) for pt in smoothed]

    def plan(
        self,
        pose: Sequence[float],
        goal_xy: Sequence[float],
        global_path: Sequence[Sequence[float]],
        obstacles: Sequence[Obstacle],
    ) -> TEBPlan:
        pose_arr = np.asarray(pose, dtype=np.float64)
        pose_xy = pose_arr[:2]
        goal = np.asarray(goal_xy, dtype=np.float64).reshape(2)

        path_pts = self._as_points(global_path)
        path_length_m = float(np.linalg.norm(goal - pose_xy)) if len(path_pts) < 2 else sum(
            float(np.linalg.norm(path_pts[idx] - path_pts[idx - 1])) for idx in range(1, len(path_pts))
        )
        sample_count = self._sample_count(path_length_m)
        if len(path_pts) < 2:
            path_pts = self._straight_reference(pose_xy, goal, sample_count)

        truncated = self._truncate_path(pose_xy, path_pts)
        band = self._resample(truncated, sample_count)
        band = self._deform_band(band, obstacles)
        band = self._smooth_band(band)
        band = self._deform_band(band, obstacles)

        lookahead_idx = int(np.clip(self.lookahead_index, 1, len(band) - 1))
        local_goal = band[lookahead_idx]
        heading_vec = band[min(lookahead_idx + 1, len(band) - 1)] - band[max(lookahead_idx - 1, 0)]
        desired_heading = float(math.atan2(heading_vec[1], heading_vec[0]))
        heading_err = float(wrap_angle(desired_heading - pose_arr[2]))

        min_clearance = self._band_clearance(band, obstacles)
        clearance_scale = 1.0 if not np.isfinite(min_clearance) else float(np.clip(min_clearance / max(TEB_CLEARANCE_M, 1e-6), 0.35, 1.0))
        v_ref = float(np.clip(TEB_TARGET_SPEED_MPS * clearance_scale, 0.08, MAX_V))
        w_ref = float(np.clip(TEB_TURN_GAIN * heading_err, -MAX_W, MAX_W))

        return TEBPlan(
            local_path=[(float(pt[0]), float(pt[1])) for pt in band],
            local_goal_xy=local_goal.astype(np.float64),
            desired_heading=desired_heading,
            v_ref=v_ref,
            w_ref=w_ref,
            min_clearance_m=min_clearance,
            feasible=bool(min_clearance >= 0.0 or not obstacles),
        )
