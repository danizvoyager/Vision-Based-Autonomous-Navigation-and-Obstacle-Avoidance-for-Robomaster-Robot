import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    from config import (
        CAMERA_FORWARD_OFFSET_M,
        BOTTLE_RADIUS_MAX_M,
        BOTTLE_RADIUS_MIN_M,
        BOTTLE_RADIUS_UNCERTAINTY_M,
        BOTTLE_RADIUS_WIDTH_SCALE,
        CAMERA_MATRIX,
        DEFAULT_OBJECT_DEPTH_MAX_RATIO,
        DEFAULT_OBJECT_DEPTH_MIN_RATIO,
        DANGER_ZONE_FAR_HALF_WIDTH_M,
        DANGER_ZONE_FAR_X_M,
        DANGER_ZONE_NEAR_HALF_WIDTH_M,
        DANGER_ZONE_NEAR_X_M,
        DEPTH_ALPHA,
        DYNAMIC_DEPTH_SHIFT_MIN_M,
        DYNAMIC_DEPTH_SHIFT_RATIO,
        DYNAMIC_EGO_COMPENSATION_ENABLE,
        DYNAMIC_EGO_DEPTH_SLACK_GAIN,
        DYNAMIC_EGO_PIXEL_SLACK_GAIN,
        DYNAMIC_PERSISTENCE_FRAMES,
        DYNAMIC_PIXEL_SHIFT_THRESH_PX,
        DYNAMIC_PREDICTION_HORIZON_S,
        DYNAMIC_LOS_AHEAD_M,
        DYNAMIC_LOS_HALF_WIDTH_M,
        DYNAMIC_MIN_CLOSING_SPEED_MPS,
        FRONTAL_OBSTACLE_INFLUENCE_AHEAD_M,
        FRONTAL_OBSTACLE_INFLUENCE_HALF_WIDTH_M,
        FRONTAL_OBSTACLE_INFLUENCE_PAD_M,
        FRONTAL_OBSTACLE_INFLUENCE_SCALE,
        GENERIC_OBSTACLE_HEIGHT_M,
        GEOMETRY_EPS,
        GUIDANCE_ZONE_AHEAD_M,
        GUIDANCE_ZONE_RADIUS_MULTIPLIER,
        MAX_DEPTH_M,
        MIN_DEPTH_M,
        OBJECT_CLASS_SIZE_GROUP,
        OBJECT_HEIGHT_PRIORS_M,
        OBSTACLE_CYLINDER_RADIUS_MAX_M,
        OBSTACLE_CYLINDER_RADIUS_MIN_M,
        OBSTACLE_CYLINDER_RADIUS_SCALE,
        OBSTACLE_INFLUENCE_RADIUS_GAIN,
        OBSTACLE_INFLUENCE_RADIUS_MAX_M,
        OBSTACLE_LIFETIME_S,
        OBSTACLE_INFLUENCE_RADIUS_SCALE,
        OBSTACLE_MARGIN_M,
        OBSTACLE_WORLD_SMOOTHING,
        OBJECT_SIZE_GROUP_HEIGHTS_M,
        ROBOT_FOOTPRINT_RADIUS_M,
        SMALL_OBJECT_DEPTH_ALPHA,
        SMALL_OBJECT_DEPTH_MAX_RATIO,
        SMALL_OBJECT_DEPTH_MIN_RATIO,
        TARGET_H,
        TARGET_W,
        TRACK_VELOCITY_SMOOTHING,
        FIXED_DEPTH_SCALE,
        fixed_depth_scale,
    )
    from control.tracking import TrackManager
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        CAMERA_FORWARD_OFFSET_M,
        BOTTLE_RADIUS_MAX_M,
        BOTTLE_RADIUS_MIN_M,
        BOTTLE_RADIUS_UNCERTAINTY_M,
        BOTTLE_RADIUS_WIDTH_SCALE,
        CAMERA_MATRIX,
        DEFAULT_OBJECT_DEPTH_MAX_RATIO,
        DEFAULT_OBJECT_DEPTH_MIN_RATIO,
        DANGER_ZONE_FAR_HALF_WIDTH_M,
        DANGER_ZONE_FAR_X_M,
        DANGER_ZONE_NEAR_HALF_WIDTH_M,
        DANGER_ZONE_NEAR_X_M,
        DEPTH_ALPHA,
        DYNAMIC_DEPTH_SHIFT_MIN_M,
        DYNAMIC_DEPTH_SHIFT_RATIO,
        DYNAMIC_EGO_COMPENSATION_ENABLE,
        DYNAMIC_EGO_DEPTH_SLACK_GAIN,
        DYNAMIC_EGO_PIXEL_SLACK_GAIN,
        DYNAMIC_PERSISTENCE_FRAMES,
        DYNAMIC_PIXEL_SHIFT_THRESH_PX,
        DYNAMIC_PREDICTION_HORIZON_S,
        DYNAMIC_LOS_AHEAD_M,
        DYNAMIC_LOS_HALF_WIDTH_M,
        DYNAMIC_MIN_CLOSING_SPEED_MPS,
        FRONTAL_OBSTACLE_INFLUENCE_AHEAD_M,
        FRONTAL_OBSTACLE_INFLUENCE_HALF_WIDTH_M,
        FRONTAL_OBSTACLE_INFLUENCE_PAD_M,
        FRONTAL_OBSTACLE_INFLUENCE_SCALE,
        GENERIC_OBSTACLE_HEIGHT_M,
        GEOMETRY_EPS,
        GUIDANCE_ZONE_AHEAD_M,
        GUIDANCE_ZONE_RADIUS_MULTIPLIER,
        MAX_DEPTH_M,
        MIN_DEPTH_M,
        OBJECT_CLASS_SIZE_GROUP,
        OBJECT_HEIGHT_PRIORS_M,
        OBSTACLE_CYLINDER_RADIUS_MAX_M,
        OBSTACLE_CYLINDER_RADIUS_MIN_M,
        OBSTACLE_CYLINDER_RADIUS_SCALE,
        OBSTACLE_INFLUENCE_RADIUS_GAIN,
        OBSTACLE_INFLUENCE_RADIUS_MAX_M,
        OBSTACLE_LIFETIME_S,
        OBSTACLE_INFLUENCE_RADIUS_SCALE,
        OBSTACLE_MARGIN_M,
        OBSTACLE_WORLD_SMOOTHING,
        OBJECT_SIZE_GROUP_HEIGHTS_M,
        ROBOT_FOOTPRINT_RADIUS_M,
        SMALL_OBJECT_DEPTH_ALPHA,
        SMALL_OBJECT_DEPTH_MAX_RATIO,
        SMALL_OBJECT_DEPTH_MIN_RATIO,
        TARGET_H,
        TARGET_W,
        TRACK_VELOCITY_SMOOTHING,
        FIXED_DEPTH_SCALE,
        fixed_depth_scale,
    )
    from ..control.tracking import TrackManager
from .depth import DepthManager
from .geometry import (
    infer_camera_model_size,
    pixel_depth_to_robot_xy,
    robot_to_world,
    scale_camera_matrix,
    world_to_robot,
)
from .ego_motion import EgoMotionCompensator

try:
    from .models import MiDaSEstimator, YOLODetector
except Exception:  # pragma: no cover - optional dependency path
    MiDaSEstimator = None
    YOLODetector = None

@dataclass
class PerceptionSnapshot:
    obstacles: List[Dict[str, float]]
    detections: List[Dict[str, object]]
    tracks: Dict[int, Dict[str, object]]
    depth_scale: float
    depth_map: Optional[np.ndarray]
    fps: float


class KnownSizeDepthHelper:
    def __init__(self, camera_matrix: np.ndarray):
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64)

    def _normalize_class_name(self, class_name: Optional[str]) -> str:
        if class_name is None:
            return ""
        return str(class_name).strip().lower()

    def _height_prior_m(self, bbox: Sequence[int], class_name: Optional[str]) -> float:
        name = self._normalize_class_name(class_name)
        if name in OBJECT_HEIGHT_PRIORS_M:
            return float(OBJECT_HEIGHT_PRIORS_M[name])

        group = OBJECT_CLASS_SIZE_GROUP.get(name, "")
        if group in OBJECT_SIZE_GROUP_HEIGHTS_M:
            return float(OBJECT_SIZE_GROUP_HEIGHTS_M[group])

        # Fallback: use a mild size hint from bbox aspect to distinguish
        # tall/slender objects from wider, furniture-like objects.
        x1, y1, x2, y2 = bbox
        pixel_h = max(1.0, float(y2 - y1))
        pixel_w = max(1.0, float(x2 - x1))
        aspect = pixel_h / pixel_w
        if aspect >= 2.0:
            return float(OBJECT_SIZE_GROUP_HEIGHTS_M.get("small", GENERIC_OBSTACLE_HEIGHT_M))
        if aspect >= 1.2:
            return float(OBJECT_SIZE_GROUP_HEIGHTS_M.get("medium", GENERIC_OBSTACLE_HEIGHT_M))
        return float(OBJECT_SIZE_GROUP_HEIGHTS_M.get("large", GENERIC_OBSTACLE_HEIGHT_M))

    def size_group(self, bbox: Sequence[int], class_name: Optional[str]) -> str:
        name = self._normalize_class_name(class_name)
        group = OBJECT_CLASS_SIZE_GROUP.get(name, "")
        if group:
            return group

        x1, y1, x2, y2 = bbox
        pixel_h = max(1.0, float(y2 - y1))
        pixel_w = max(1.0, float(x2 - x1))
        aspect = pixel_h / pixel_w
        if aspect >= 2.0:
            return "small"
        if aspect >= 1.2:
            return "medium"
        return "large"

    def estimate_metric_depth(self, bbox: Sequence[int], class_name: Optional[str] = None) -> Optional[float]:
        _, y1, _, y2 = bbox
        pixel_h = max(1.0, float(y2 - y1))
        fy = float(self.camera_matrix[1, 1])
        obstacle_height_m = self._height_prior_m(bbox, class_name)
        depth = fy * obstacle_height_m / pixel_h
        if not np.isfinite(depth):
            return None
        return float(np.clip(depth, MIN_DEPTH_M, MAX_DEPTH_M))


class ObstaclePerception:
    """Real-time perception: YOLO detection + MiDaS depth + projection + tracking."""

    def __init__(self, frame_shape=None, weights: Optional[str] = None, use_midas: bool = True):
        if YOLODetector is None:
            raise RuntimeError(
                "YOLO dependencies are not available. Install ultralytics in the active environment."
            )
        if use_midas and MiDaSEstimator is None:
            raise RuntimeError("MiDaS dependencies are not available in the active environment.")
        if weights is not None and not os.path.exists(weights):
            raise FileNotFoundError(f"YOLO weights not found: {weights}")

        if frame_shape is not None:
            h0, w0 = frame_shape[:2]
        else:
            h0, w0 = TARGET_H, TARGET_W

        self.detector = YOLODetector(weights=weights) if weights else YOLODetector()
        self.depth_model = MiDaSEstimator() if use_midas else None
        self.depth_manager = DepthManager()
        if FIXED_DEPTH_SCALE:
            self.depth_manager.update_scale(fixed_depth_scale)
        self.ego_motion = EgoMotionCompensator()
        self.track_manager = TrackManager()
        self.frame_size = (int(w0), int(h0))
        self._calibration_size = infer_camera_model_size(CAMERA_MATRIX)
        self.scaled_camera_matrix = scale_camera_matrix(
            CAMERA_MATRIX,
            orig_size=self._calibration_size,
            target_size=self.frame_size,
        )
        self.depth_helper = KnownSizeDepthHelper(self.scaled_camera_matrix)

        self.prev_world: Dict[int, np.ndarray] = {}
        self.velocity_world: Dict[int, np.ndarray] = {}
        self.obstacle_world: Dict[int, Dict[str, float]] = {}
        self.track_motion: Dict[int, Dict[str, float]] = {}
        self.last_timestamp: Optional[float] = None

    def _ensure_projection_model(self, frame_shape):
        h, w = frame_shape[:2]
        if (int(w), int(h)) == self.frame_size:
            return
        self.frame_size = (int(w), int(h))
        self.scaled_camera_matrix = scale_camera_matrix(
            CAMERA_MATRIX,
            orig_size=self._calibration_size,
            target_size=self.frame_size,
        )
        self.depth_helper = KnownSizeDepthHelper(self.scaled_camera_matrix)

    def _estimate_width(self, bbox: Sequence[int], depth_m: float) -> float:
        x1, _, x2, _ = bbox
        pixel_w = max(1.0, float(x2 - x1))
        fx = float(self.scaled_camera_matrix[0, 0])
        width_m = pixel_w * depth_m / max(fx, 1e-6)
        return float(np.clip(width_m, 0.05, 0.70))

    @staticmethod
    def _normalize_class_name(class_name: Optional[str]) -> str:
        if class_name is None:
            return ""
        return str(class_name).strip().lower()

    def _estimate_cylinder_radius(self, width_m: float, class_name: Optional[str] = None) -> float:
        name = self._normalize_class_name(class_name)
        if name == "bottle":
            diameter_m = BOTTLE_RADIUS_WIDTH_SCALE * float(width_m)
            radius_m = 0.5 * diameter_m + BOTTLE_RADIUS_UNCERTAINTY_M
            return float(np.clip(radius_m, BOTTLE_RADIUS_MIN_M, BOTTLE_RADIUS_MAX_M))
        radius_m = OBSTACLE_CYLINDER_RADIUS_SCALE * float(width_m)
        return float(np.clip(radius_m, OBSTACLE_CYLINDER_RADIUS_MIN_M, OBSTACLE_CYLINDER_RADIUS_MAX_M))

    def _effective_radius(self, raw_radius_m: float) -> float:
        return float(raw_radius_m + ROBOT_FOOTPRINT_RADIUS_M + OBSTACLE_MARGIN_M)

    def _influence_radius(self, effective_radius_m: float, x_robot: float, y_robot: float) -> float:
        base_influence = OBSTACLE_INFLUENCE_RADIUS_GAIN * max(
            effective_radius_m,
            OBSTACLE_INFLUENCE_RADIUS_SCALE * effective_radius_m,
        )
        if not (0.0 <= x_robot <= FRONTAL_OBSTACLE_INFLUENCE_AHEAD_M):
            return float(min(base_influence, OBSTACLE_INFLUENCE_RADIUS_MAX_M))
        if abs(y_robot) > FRONTAL_OBSTACLE_INFLUENCE_HALF_WIDTH_M:
            return float(min(base_influence, OBSTACLE_INFLUENCE_RADIUS_MAX_M))

        ahead_weight = 1.0 - (x_robot / max(FRONTAL_OBSTACLE_INFLUENCE_AHEAD_M, GEOMETRY_EPS))
        lateral_weight = 1.0 - (abs(y_robot) / max(FRONTAL_OBSTACLE_INFLUENCE_HALF_WIDTH_M, GEOMETRY_EPS))
        frontal_weight = float(np.clip(ahead_weight * lateral_weight, 0.0, 1.0))
        boosted_influence = OBSTACLE_INFLUENCE_RADIUS_GAIN * (
            FRONTAL_OBSTACLE_INFLUENCE_SCALE * effective_radius_m
            + FRONTAL_OBSTACLE_INFLUENCE_PAD_M * frontal_weight
        )
        return float(min(max(base_influence, boosted_influence), OBSTACLE_INFLUENCE_RADIUS_MAX_M))

    def _estimate_scale_from_detections(self, detections, depth_map):
        if depth_map is None or len(detections) == 0:
            return self.depth_manager.depth_scale

        scales = []
        for det in detections:
            bbox = det["bbox"]
            metric_depth = self.depth_helper.estimate_metric_depth(
                bbox,
                det.get("class_name"),
            )
            if metric_depth is None:
                continue

            raw_depth = self.depth_manager.sample_object_depth(bbox)
            if raw_depth is None or not np.isfinite(raw_depth) or raw_depth <= 1e-6:
                continue
            scales.append(metric_depth / raw_depth)

        if not scales:
            return self.depth_manager.depth_scale

        new_scale = float(np.median(scales))
        return DEPTH_ALPHA * self.depth_manager.depth_scale + (1.0 - DEPTH_ALPHA) * new_scale

    def _depth_fusion_params(self, bbox, class_name: Optional[str] = None):
        group = self.depth_helper.size_group(bbox, class_name)
        if group == "small":
            return SMALL_OBJECT_DEPTH_ALPHA, SMALL_OBJECT_DEPTH_MIN_RATIO, SMALL_OBJECT_DEPTH_MAX_RATIO
        return DEPTH_ALPHA, DEFAULT_OBJECT_DEPTH_MIN_RATIO, DEFAULT_OBJECT_DEPTH_MAX_RATIO

    def _sample_detection_depth(self, bbox, class_name: Optional[str] = None):
        raw_depth = self.depth_manager.sample_object_depth(bbox)
        metric_depth_hint = self.depth_helper.estimate_metric_depth(bbox, class_name)

        if raw_depth is None and metric_depth_hint is None:
            return None
        if raw_depth is None:
            return metric_depth_hint
        if metric_depth_hint is None:
            depth_m = raw_depth * self.depth_manager.depth_scale
            return float(np.clip(depth_m, MIN_DEPTH_M, MAX_DEPTH_M))

        depth_midas = float(raw_depth * self.depth_manager.depth_scale)
        depth_alpha, min_ratio, max_ratio = self._depth_fusion_params(bbox, class_name)
        fused = depth_alpha * depth_midas + (1.0 - depth_alpha) * metric_depth_hint
        fused = min(fused, max_ratio * metric_depth_hint)
        fused = max(fused, min_ratio * metric_depth_hint)
        return float(np.clip(fused, MIN_DEPTH_M, MAX_DEPTH_M))

    @staticmethod
    def _bbox_center(bbox: Sequence[int]) -> np.ndarray:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float64)

    def _dynamic_motion_state(
        self,
        track_id: int,
        bbox: Sequence[int],
        depth_m: float,
        motion_bbox: Optional[Sequence[int]] = None,
        motion_depth_m: Optional[float] = None,
        ego_translation_m: float = 0.0,
        camera_fx: Optional[float] = None,
    ):
        center = self._bbox_center(motion_bbox if motion_bbox is not None else bbox)
        raw_center = self._bbox_center(bbox)
        comparison_depth = float(depth_m if motion_depth_m is None else motion_depth_m)
        prev = self.track_motion.get(track_id)
        if prev is None:
            self.track_motion[track_id] = {
                "center_x": float(raw_center[0]),
                "center_y": float(raw_center[1]),
                "depth_m": float(depth_m),
                "candidate_frames": 0,
                "pixel_shift_px": 0.0,
                "depth_shift_m": 0.0,
            }
            return False, 0, 0.0, 0.0

        prev_center = np.array(
            [float(prev.get("center_x", center[0])), float(prev.get("center_y", center[1]))],
            dtype=np.float64,
        )
        prev_depth = float(prev.get("depth_m", depth_m))
        pixel_shift_px = float(np.linalg.norm(center - prev_center))
        scene_depth_m = max(float(comparison_depth), prev_depth, MIN_DEPTH_M)
        depth_shift_thresh_m = max(DYNAMIC_DEPTH_SHIFT_MIN_M, DYNAMIC_DEPTH_SHIFT_RATIO * scene_depth_m)
        pixel_shift_thresh_px = float(DYNAMIC_PIXEL_SHIFT_THRESH_PX)
        if DYNAMIC_EGO_COMPENSATION_ENABLE:
            ego_translation_m = max(0.0, float(ego_translation_m))
            if camera_fx is not None and np.isfinite(camera_fx):
                pixel_shift_thresh_px += (
                    DYNAMIC_EGO_PIXEL_SLACK_GAIN
                    * abs(float(camera_fx))
                    * ego_translation_m
                    / max(scene_depth_m, GEOMETRY_EPS)
                )
            depth_shift_thresh_m += DYNAMIC_EGO_DEPTH_SLACK_GAIN * ego_translation_m
        depth_shift_m = abs(float(comparison_depth) - prev_depth)
        candidate_dynamic = bool(
            pixel_shift_px >= pixel_shift_thresh_px or depth_shift_m >= depth_shift_thresh_m
        )
        candidate_frames = int(prev.get("candidate_frames", 0)) + 1 if candidate_dynamic else 0

        self.track_motion[track_id] = {
            "center_x": float(raw_center[0]),
            "center_y": float(raw_center[1]),
            "depth_m": float(depth_m),
            "candidate_frames": int(candidate_frames),
            "pixel_shift_px": float(pixel_shift_px),
            "depth_shift_m": float(depth_shift_m),
            "pixel_shift_thresh_px": float(pixel_shift_thresh_px),
            "depth_shift_thresh_m": float(depth_shift_thresh_m),
        }
        return bool(candidate_frames >= DYNAMIC_PERSISTENCE_FRAMES), candidate_frames, pixel_shift_px, depth_shift_m

    def _in_danger_zone(self, x_robot: float, y_robot: float) -> bool:
        if x_robot < DANGER_ZONE_NEAR_X_M or x_robot > DANGER_ZONE_FAR_X_M:
            return False

        x_span = max(DANGER_ZONE_FAR_X_M - DANGER_ZONE_NEAR_X_M, GEOMETRY_EPS)
        alpha = (x_robot - DANGER_ZONE_NEAR_X_M) / x_span
        half_width = (1.0 - alpha) * DANGER_ZONE_NEAR_HALF_WIDTH_M + alpha * DANGER_ZONE_FAR_HALF_WIDTH_M
        return bool(abs(y_robot) <= half_width)

    def _dynamic_requires_attention(
        self,
        x_robot: float,
        y_robot: float,
        vx_robot: float,
        vy_robot: float,
        pred_x_robot: float,
        pred_y_robot: float,
    ) -> bool:
        if self._in_danger_zone(x_robot, y_robot):
            return True

        dist = float(np.hypot(x_robot, y_robot))
        if dist <= GEOMETRY_EPS:
            return True

        closing_speed = -((x_robot * vx_robot) + (y_robot * vy_robot)) / dist
        moving_toward_center = (y_robot * vy_robot) < 0.0 or (y_robot * pred_y_robot) <= 0.0
        predicted_in_los = bool(
            0.0 <= pred_x_robot <= DYNAMIC_LOS_AHEAD_M and abs(pred_y_robot) <= DYNAMIC_LOS_HALF_WIDTH_M
        )
        moving_away = closing_speed <= 0.0 and abs(pred_y_robot) >= abs(y_robot)

        if moving_away:
            return False
        if predicted_in_los and closing_speed >= DYNAMIC_MIN_CLOSING_SPEED_MPS:
            return True
        if moving_toward_center and 0.0 <= x_robot <= DYNAMIC_LOS_AHEAD_M and closing_speed >= DYNAMIC_MIN_CLOSING_SPEED_MPS:
            return True
        return False

    def process_frame(
        self,
        frame: np.ndarray,
        robot_pose: Sequence[float],
        timestamp: Optional[float] = None,
        robot_state: Optional[Sequence[float]] = None,
        robot_state_timestamp: Optional[float] = None,
        return_debug: bool = False,
    ):
        start_time = time.time()
        if timestamp is None:
            timestamp = start_time

        self._ensure_projection_model(frame.shape)
        frame_h, frame_w = frame.shape[:2]

        raw_detections = self.detector.detect(frame) if self.ego_motion.enabled else self.detector.track(frame)

        depth_map = None
        if self.depth_model is not None:
            depth_map = self.depth_model.estimate_full_depth(frame)
            self.depth_manager.update_depth_map(depth_map)
            if not FIXED_DEPTH_SCALE:
                self.depth_manager.update_scale(self._estimate_scale_from_detections(raw_detections, depth_map))

        detections = self.ego_motion.compensate(
            raw_detections,
            robot_state=robot_state if robot_state is not None else robot_pose,
            timestamp=timestamp,
            camera_matrix=self.scaled_camera_matrix,
            frame_shape=frame.shape,
            depth_estimator=self._sample_detection_depth,
            state_timestamp=robot_state_timestamp,
        )
        tracks = self.track_manager.update_with_detections(detections)

        dt = 0.10 if self.last_timestamp is None else max(timestamp - self.last_timestamp, 1e-3)
        self.last_timestamp = timestamp
        ego_debug = dict(getattr(self.ego_motion, "last_debug", {}) or {})
        ego_translation_m = float(ego_debug.get("translation_m", 0.0) or 0.0)
        if robot_state is not None:
            state_arr = np.asarray(robot_state, dtype=np.float64).reshape(-1)
            if state_arr.size >= 4 and np.isfinite(state_arr[3]):
                ego_translation_m = max(ego_translation_m, abs(float(state_arr[3])) * dt)

        obstacles: List[Dict[str, float]] = []
        live_track_ids = set()

        for track_id, track in tracks.items():
            bbox = track["bbox"]
            class_name = track.get("class_name", "obstacle")
            misses = int(self.track_manager.misses.get(track_id, 0))
            state = self.obstacle_world.get(track_id)

            if misses == 0:
                depth_meas_m = self._sample_detection_depth(bbox, class_name)
                if depth_meas_m is None:
                    continue

                width_m_meas = self._estimate_width(bbox, depth_meas_m)

                u = int((bbox[0] + bbox[2]) / 2)
                x_robot_meas, y_robot_meas = pixel_depth_to_robot_xy(u, depth_meas_m, self.scaled_camera_matrix)
                x_robot_meas += CAMERA_FORWARD_OFFSET_M
                x_world_meas, y_world_meas = robot_to_world(x_robot_meas, y_robot_meas, robot_pose)

                if state is not None:
                    x_world = OBSTACLE_WORLD_SMOOTHING * float(state["x"]) + (1.0 - OBSTACLE_WORLD_SMOOTHING) * x_world_meas
                    y_world = OBSTACLE_WORLD_SMOOTHING * float(state["y"]) + (1.0 - OBSTACLE_WORLD_SMOOTHING) * y_world_meas
                    width_m = OBSTACLE_WORLD_SMOOTHING * float(state["width_m"]) + (1.0 - OBSTACLE_WORLD_SMOOTHING) * width_m_meas
                    depth_m = OBSTACLE_WORLD_SMOOTHING * float(state["depth_m"]) + (1.0 - OBSTACLE_WORLD_SMOOTHING) * depth_meas_m
                else:
                    x_world = x_world_meas
                    y_world = y_world_meas
                    width_m = width_m_meas
                    depth_m = float(depth_meas_m)

                radius_m = self._estimate_cylinder_radius(width_m, class_name=class_name)
                effective_radius_m = self._effective_radius(radius_m)
                x_robot, y_robot = world_to_robot(x_world, y_world, robot_pose)
                influence_radius_m = self._influence_radius(effective_radius_m, x_robot, y_robot)

                prev = self.prev_world.get(track_id, np.array([x_world, y_world], dtype=np.float64))
                cur = np.array([x_world, y_world], dtype=np.float64)
                vel_raw = (cur - prev) / dt
                prev_vel = self.velocity_world.get(track_id, vel_raw)
                vel = TRACK_VELOCITY_SMOOTHING * prev_vel + (1.0 - TRACK_VELOCITY_SMOOTHING) * vel_raw
                is_dynamic, dynamic_frames, pixel_shift_px, depth_shift_m = self._dynamic_motion_state(
                    int(track_id),
                    bbox,
                    float(depth_meas_m),
                    motion_bbox=track.get("match_bbox"),
                    motion_depth_m=track.get("match_depth_m"),
                    ego_translation_m=ego_translation_m,
                    camera_fx=float(self.scaled_camera_matrix[0, 0]),
                )

                self.prev_world[track_id] = cur
                self.velocity_world[track_id] = vel
                state = {
                    "x": float(x_world),
                    "y": float(y_world),
                    "width_m": float(width_m),
                    "depth_m": float(depth_m),
                    "r": float(radius_m),
                    "r_eff": float(effective_radius_m),
                    "field_r": float(effective_radius_m),
                    "influence_r": float(influence_radius_m),
                    "class_name": class_name,
                    "bbox_width_px": float(max(1, bbox[2] - bbox[0])),
                    "bbox_height_px": float(max(1, bbox[3] - bbox[1])),
                    "bbox_area_norm": float(
                        ((max(1, bbox[2] - bbox[0]) * max(1, bbox[3] - bbox[1])) / float(frame_w * frame_h))
                    ),
                    "dynamic": bool(is_dynamic),
                    "dynamic_frames": int(dynamic_frames),
                    "pixel_shift_px": float(pixel_shift_px),
                    "depth_shift_m": float(depth_shift_m),
                    "last_seen_ts": float(timestamp),
                }
                self.obstacle_world[track_id] = state
            elif state is not None:
                if timestamp - float(state.get("last_seen_ts", timestamp)) > OBSTACLE_LIFETIME_S:
                    continue
                x_world = float(state["x"])
                y_world = float(state["y"])
                width_m = float(state["width_m"])
                depth_m = float(state["depth_m"])
                radius_m = float(state["r"])
                effective_radius_m = float(state.get("r_eff", self._effective_radius(radius_m)))
                x_robot, y_robot = world_to_robot(x_world, y_world, robot_pose)
                influence_radius_m = self._influence_radius(effective_radius_m, x_robot, y_robot)
                vel = self.velocity_world.get(track_id, np.zeros(2, dtype=np.float64))
                is_dynamic = bool(state.get("dynamic", False))
                dynamic_frames = int(state.get("dynamic_frames", 0))
                pixel_shift_px = float(state.get("pixel_shift_px", 0.0))
                depth_shift_m = float(state.get("depth_shift_m", 0.0))
            else:
                continue

            live_track_ids.add(track_id)

            speed = float(np.linalg.norm(vel))
            cur = np.array([x_world, y_world], dtype=np.float64)
            pred = cur + vel * DYNAMIC_PREDICTION_HORIZON_S
            vx_robot, vy_robot = world_to_robot(float(vel[0]), float(vel[1]), (0.0, 0.0, robot_pose[2]))
            pred_x_robot, pred_y_robot = world_to_robot(float(pred[0]), float(pred[1]), robot_pose)
            guidance_half_width_m = GUIDANCE_ZONE_RADIUS_MULTIPLIER * float(radius_m)
            in_danger_zone = self._in_danger_zone(float(x_robot), float(y_robot))
            in_guidance_zone = bool(
                0.0 <= x_robot <= GUIDANCE_ZONE_AHEAD_M and abs(y_robot) <= guidance_half_width_m
            )
            dynamic_requires_attention = self._dynamic_requires_attention(
                float(x_robot),
                float(y_robot),
                float(vx_robot),
                float(vy_robot),
                float(pred_x_robot),
                float(pred_y_robot),
            ) if is_dynamic else False
            planning_relevant = bool(dynamic_requires_attention) if is_dynamic else bool(in_danger_zone)

            obstacles.append(
                {
                    "track_id": int(track_id),
                    "x": float(x_world),
                    "y": float(y_world),
                    "x_robot": float(x_robot),
                    "y_robot": float(y_robot),
                    "vx": float(vel[0]),
                    "vy": float(vel[1]),
                    "vx_robot": float(vx_robot),
                    "vy_robot": float(vy_robot),
                    "r": float(radius_m),
                    "r_eff": float(effective_radius_m),
                    "field_r": float(state.get("field_r", effective_radius_m)),
                    "influence_r": float(influence_radius_m),
                    "width_m": float(width_m),
                    "dynamic": is_dynamic,
                    "in_danger_zone": in_danger_zone,
                    "in_guidance_zone": in_guidance_zone,
                    "dynamic_requires_attention": bool(dynamic_requires_attention),
                    "dynamic_frames": int(dynamic_frames),
                    "pixel_shift_px": float(pixel_shift_px),
                    "depth_shift_m": float(depth_shift_m),
                    "planning_relevant": bool(planning_relevant),
                    "guidance_half_width_m": float(guidance_half_width_m),
                    "pred_x": float(pred[0]),
                    "pred_y": float(pred[1]),
                    "pred_x_robot": float(pred_x_robot),
                    "pred_y_robot": float(pred_y_robot),
                    "closing_speed_mps": float(
                        0.0 if np.hypot(x_robot, y_robot) <= GEOMETRY_EPS
                        else -((x_robot * vx_robot) + (y_robot * vy_robot)) / np.hypot(x_robot, y_robot)
                    ),
                    "speed": speed,
                    "class_name": class_name,
                    "depth_m": float(depth_m),
                    "bbox_width_px": float(state.get("bbox_width_px", max(1, bbox[2] - bbox[0]))),
                    "bbox_height_px": float(state.get("bbox_height_px", max(1, bbox[3] - bbox[1]))),
                    "bbox_area_norm": float(
                        state.get(
                            "bbox_area_norm",
                            ((max(1, bbox[2] - bbox[0]) * max(1, bbox[3] - bbox[1])) / float(frame_w * frame_h)),
                        )
                    ),
                }
            )

        stale = [track_id for track_id in list(self.prev_world.keys()) if track_id not in live_track_ids]
        for track_id in stale:
            del self.prev_world[track_id]
            self.velocity_world.pop(track_id, None)
            self.obstacle_world.pop(track_id, None)
            self.track_motion.pop(track_id, None)

        snapshot = PerceptionSnapshot(
            obstacles=obstacles,
            detections=detections,
            tracks=tracks,
            depth_scale=float(self.depth_manager.depth_scale),
            depth_map=depth_map,
            fps=1.0 / max(time.time() - start_time, 1e-6),
        )
        return snapshot if return_debug else obstacles
