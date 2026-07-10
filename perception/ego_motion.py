import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

try:
    from config import CAMERA_FORWARD_OFFSET_M, EGO_MOTION_COMPENSATOR
    from .geometry import pixel_depth_to_robot_xy, robot_to_world, world_to_robot
except ImportError:  # pragma: no cover - package fallback
    from ..config import CAMERA_FORWARD_OFFSET_M, EGO_MOTION_COMPENSATOR
    from .geometry import pixel_depth_to_robot_xy, robot_to_world, world_to_robot


Detection = Dict[str, object]
DepthEstimator = Callable[[Sequence[int], Optional[str]], Optional[float]]


def _wrap_angle(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def _finite_or(value, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return value if math.isfinite(value) else float(fallback)


class EgoMotionCompensator:
    """
    Adds frame-to-frame ego-motion matching hints to detections before tracking.

    The raw detection bbox stays in the current camera frame for depth/projection.
    ``match_bbox`` and ``match_center`` are projected back into the previous frame
    so the obstacle tracker can associate static objects while the robot moves.
    """

    def __init__(self, config: Optional[Dict[str, object]] = None):
        cfg = dict(EGO_MOTION_COMPENSATOR if config is None else config)
        self.enabled = bool(cfg.get("enabled", True))
        self.motion_model = str(cfg.get("motion_model", "constant_velocity_2d"))
        self.linear_velocity = float(cfg.get("linear_velocity", 0.1))
        self.angular_velocity_threshold = float(cfg.get("angular_velocity_threshold", 0.02))
        self.max_translation_per_frame = float(cfg.get("max_translation_per_frame", 0.02))
        self.max_rotation_per_frame = float(cfg.get("max_rotation_per_frame", 0.05))
        self.time_sync_tolerance = float(cfg.get("time_sync_tolerance", 0.01))
        self.position_covariance = float(cfg.get("position_covariance", 0.005))
        self.yaw_covariance = float(cfg.get("yaw_covariance", 0.005))
        self.outlier_rejection_sigma = float(cfg.get("outlier_rejection_sigma", 2.5))
        self.smoothing_alpha = float(np.clip(cfg.get("smoothing_alpha", 0.7), 0.0, 0.999))

        self._last_pose: Optional[np.ndarray] = None
        self._last_timestamp: Optional[float] = None
        self._smoothed_v = 0.0
        self._smoothed_w = 0.0
        self.last_debug: Dict[str, object] = {}

    def reset(self) -> None:
        self._last_pose = None
        self._last_timestamp = None
        self._smoothed_v = 0.0
        self._smoothed_w = 0.0
        self.last_debug = {}

    def _state_parts(self, robot_state: Sequence[float]):
        state = np.asarray(robot_state, dtype=np.float64).reshape(-1)
        if state.size < 3:
            raise ValueError("robot_state must contain at least x, y, yaw")

        pose = state[:3].astype(np.float64)
        v = _finite_or(state[3], 0.0) if state.size >= 4 else 0.0
        w = _finite_or(state[4], 0.0) if state.size >= 5 else 0.0
        return pose, v, w

    def _smooth_velocity(self, v: float, w: float):
        alpha = self.smoothing_alpha
        self._smoothed_v = alpha * self._smoothed_v + (1.0 - alpha) * float(v)
        self._smoothed_w = alpha * self._smoothed_w + (1.0 - alpha) * float(w)
        return self._smoothed_v, self._smoothed_w

    def _constant_velocity_previous_pose(self, current_pose: np.ndarray, dt: float, v: float, w: float):
        translation = float(np.clip(v * dt, -self.max_translation_per_frame, self.max_translation_per_frame))
        yaw_delta = 0.0 if abs(w) < self.angular_velocity_threshold else float(w * dt)
        yaw_delta = float(np.clip(yaw_delta, -self.max_rotation_per_frame, self.max_rotation_per_frame))

        yaw = float(current_pose[2])
        prev_pose = current_pose.copy()
        prev_pose[0] -= translation * math.cos(yaw)
        prev_pose[1] -= translation * math.sin(yaw)
        prev_pose[2] = _wrap_angle(float(current_pose[2]) - yaw_delta)
        return prev_pose, translation, yaw_delta

    def _previous_pose(self, current_pose: np.ndarray, dt: float, v: float, w: float, synced: bool):
        fallback_pose, fallback_translation, fallback_yaw_delta = self._constant_velocity_previous_pose(
            current_pose,
            dt,
            v,
            w,
        )
        if self._last_pose is None or not synced:
            return fallback_pose, fallback_translation, fallback_yaw_delta, not synced

        delta_xy = current_pose[:2] - self._last_pose[:2]
        measured_translation = float(np.linalg.norm(delta_xy))
        measured_yaw_delta = _wrap_angle(float(current_pose[2]) - float(self._last_pose[2]))

        expected_translation = abs(float(v)) * dt
        expected_yaw_delta = abs(float(w)) * dt
        pos_sigma = self.outlier_rejection_sigma * math.sqrt(max(self.position_covariance, 1e-12))
        yaw_sigma = self.outlier_rejection_sigma * math.sqrt(max(self.yaw_covariance, 1e-12))
        is_outlier = (
            abs(measured_translation - expected_translation) > pos_sigma
            or abs(abs(measured_yaw_delta) - expected_yaw_delta) > yaw_sigma
        )
        if is_outlier:
            return fallback_pose, fallback_translation, fallback_yaw_delta, True

        if measured_translation > self.max_translation_per_frame:
            delta_xy = delta_xy * (self.max_translation_per_frame / max(measured_translation, 1e-9))
            measured_translation = self.max_translation_per_frame

        measured_w = measured_yaw_delta / max(dt, 1e-6)
        if abs(measured_w) < self.angular_velocity_threshold:
            measured_yaw_delta = 0.0
        measured_yaw_delta = float(
            np.clip(measured_yaw_delta, -self.max_rotation_per_frame, self.max_rotation_per_frame)
        )

        prev_pose = current_pose.copy()
        prev_pose[:2] = current_pose[:2] - delta_xy
        prev_pose[2] = _wrap_angle(float(current_pose[2]) - measured_yaw_delta)
        return prev_pose, measured_translation, measured_yaw_delta, False

    @staticmethod
    def _clip_bbox(bbox, frame_shape):
        frame_h, frame_w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = int(np.clip(round(x1), 0, max(frame_w - 1, 0)))
        y1 = int(np.clip(round(y1), 0, max(frame_h - 1, 0)))
        x2 = int(np.clip(round(x2), x1 + 1, max(frame_w, x1 + 1)))
        y2 = int(np.clip(round(y2), y1 + 1, max(frame_h, y1 + 1)))
        return [x1, y1, x2, y2]

    def _compensate_detection(
        self,
        det: Detection,
        current_pose: np.ndarray,
        previous_pose: np.ndarray,
        camera_matrix: np.ndarray,
        frame_shape,
        depth_estimator: Optional[DepthEstimator],
    ) -> Detection:
        out = det.copy()
        bbox = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
        out["raw_bbox"] = list(bbox)
        out["raw_center"] = tuple(det.get("center", ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)))

        if depth_estimator is None:
            return out

        depth_m = depth_estimator(bbox, det.get("class_name"))
        if depth_m is None or not math.isfinite(float(depth_m)) or float(depth_m) <= 1e-6:
            return out

        fx = float(camera_matrix[0, 0])
        cx = float(camera_matrix[0, 2])
        u_current = float(out["raw_center"][0])
        y_current = float(out["raw_center"][1])

        x_robot, y_robot = pixel_depth_to_robot_xy(u_current, float(depth_m), camera_matrix)
        x_robot += CAMERA_FORWARD_OFFSET_M
        x_world, y_world = robot_to_world(x_robot, y_robot, current_pose)
        prev_x_robot, prev_y_robot = world_to_robot(x_world, y_world, previous_pose)
        prev_depth_m = float(prev_x_robot - CAMERA_FORWARD_OFFSET_M)
        if prev_depth_m <= 1e-6:
            return out

        u_previous = cx - (fx * prev_y_robot / prev_depth_m)
        width = max(1.0, float(bbox[2] - bbox[0]))
        height = max(1.0, float(bbox[3] - bbox[1]))
        scale = float(np.clip(float(depth_m) / prev_depth_m, 0.5, 2.0))
        match_w = width * scale
        match_h = height * scale

        match_bbox = self._clip_bbox(
            [
                u_previous - 0.5 * match_w,
                y_current - 0.5 * match_h,
                u_previous + 0.5 * match_w,
                y_current + 0.5 * match_h,
            ],
            frame_shape,
        )
        out["match_bbox"] = match_bbox
        out["match_center"] = (
            int((match_bbox[0] + match_bbox[2]) / 2),
            int((match_bbox[1] + match_bbox[3]) / 2),
        )
        out["match_depth_m"] = float(prev_depth_m)
        out["ego_compensated"] = True
        out["ego_depth_m"] = float(depth_m)
        return out

    def compensate(
        self,
        detections: List[Detection],
        robot_state: Optional[Sequence[float]],
        timestamp: Optional[float],
        camera_matrix: np.ndarray,
        frame_shape,
        depth_estimator: Optional[DepthEstimator] = None,
        state_timestamp: Optional[float] = None,
    ) -> List[Detection]:
        if not self.enabled or robot_state is None or timestamp is None:
            return [det.copy() for det in detections]

        current_pose, v, w = self._state_parts(robot_state)
        v, w = self._smooth_velocity(v, w)
        if self._last_timestamp is None:
            self._last_pose = current_pose.copy()
            self._last_timestamp = float(timestamp)
            self.last_debug = {
                "enabled": True,
                "initialized": True,
                "speed_mps": float(v),
                "yaw_rate_radps": float(w),
                "translation_m": 0.0,
                "yaw_delta_rad": 0.0,
                "compensated_count": 0,
            }
            return [det.copy() for det in detections]

        dt = max(float(timestamp) - float(self._last_timestamp), 1e-3)
        synced = True
        if state_timestamp is not None:
            synced = abs(float(timestamp) - float(state_timestamp)) <= self.time_sync_tolerance

        previous_pose, translation_m, yaw_delta, fallback_used = self._previous_pose(
            current_pose,
            dt,
            v,
            w,
            synced,
        )
        compensated = [
            self._compensate_detection(
                det,
                current_pose,
                previous_pose,
                camera_matrix,
                frame_shape,
                depth_estimator,
            )
            for det in detections
        ]

        compensated_count = sum(1 for det in compensated if det.get("ego_compensated", False))
        self.last_debug = {
            "enabled": True,
            "initialized": False,
            "dt": float(dt),
            "speed_mps": float(v),
            "yaw_rate_radps": float(w),
            "translation_m": float(translation_m),
            "yaw_delta_rad": float(yaw_delta),
            "fallback_used": bool(fallback_used),
            "compensated_count": int(compensated_count),
        }
        self._last_pose = current_pose.copy()
        self._last_timestamp = float(timestamp)
        return compensated
