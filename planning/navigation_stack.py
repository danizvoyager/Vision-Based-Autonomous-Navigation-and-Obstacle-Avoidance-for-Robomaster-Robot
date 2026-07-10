from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from mapping import PerceptionMapFusion
    from config import (
        CLOSE_GOAL_DOCK_DIST_M,
        CLOSE_GOAL_DOCK_SPEED_MPS,
        CLOSE_GOAL_MAX_SPEED_MPS,
        CLOSE_GOAL_SWITCH_DIST_M,
        CONTROL_DT,
        CORRIDOR_GUIDANCE_MAX_W_RADPS,
        DSTAR_ENABLE,
        DSTAR_OBSTACLE_THRESHOLD,
        DSTAR_SIDEPASS_ACTIVATION_MAX_X_M,
        DSTAR_SIDEPASS_ACTIVATION_MIN_X_M,
        DSTAR_SIDEPASS_CLEARANCE_M,
        DSTAR_SIDEPASS_ENABLE,
        DSTAR_SIDEPASS_MAX_ABS_Y_M,
        DSTAR_SIDEPASS_WAYPOINT_FORWARD_PAD_M,
        DSTAR_SIDEPASS_WAYPOINT_TOL_M,
        DSTAR_SIDEPASS_X_BIAS_SCALE,
        DSTAR_REJOIN_FORWARD_PAD_M,
        DSTAR_REJOIN_LATERAL_SCALE,
        DSTAR_REJOIN_WAYPOINT_TOL_M,
        GOAL_TOL,
        GOAL_TRACK_HEADING_GAIN,
        GOAL_TRACK_LOOKAHEAD_M,
        GOAL_TRACK_TURN_GAIN,
        MAX_V,
        MAX_W,
        PATH_TRACK_MIN_FORWARD_FRACTION,
        PATH_TRACK_FLOOR_DISABLE_HEADING_RAD,
        PATH_TRACK_MIN_FORWARD_SPEED_MPS,
        ROBOT_RADIUS,
        SIDEPASS_CONTROL_ALIGN_SLOWDOWN_RAD,
        SIDEPASS_CONTROL_CREEP_SPEED_MPS,
        SIDEPASS_CONTROL_MAX_W_RADPS,
        SIDEPASS_CONTROL_SPEED_MPS,
        SIDEPASS_CONTROL_TURN_GAIN,
        SIDEPASS_LATERAL_PROGRESS_RATIO,
        SIDEPASS_LOST_CANCEL_STEPS,
        SIDEPASS_REJOIN_HEADING_RELEASE_RAD,
        SIDEPASS_REJOIN_MAX_W_RADPS,
        SIDEPASS_REJOIN_SETTLE_DIST_M,
        SIDEPASS_REJOIN_SPEED_MPS,
        SIDEPASS_REJOIN_TRANSITION_STEPS,
        TEB_ENABLE,
        TRACKING_REFERENCE_LOOKAHEAD_STEPS,
        TRACKER_CROSSTRACK_RESET_M,
    )
    from control.lqr_tracker import LQITracker
    from localization.pose_fusion import wrap_angle
except ImportError:  # pragma: no cover - package fallback
    from ..mapping import PerceptionMapFusion
    from ..config import (
        CLOSE_GOAL_DOCK_DIST_M,
        CLOSE_GOAL_DOCK_SPEED_MPS,
        CLOSE_GOAL_MAX_SPEED_MPS,
        CLOSE_GOAL_SWITCH_DIST_M,
        CONTROL_DT,
        CORRIDOR_GUIDANCE_MAX_W_RADPS,
        DSTAR_ENABLE,
        DSTAR_OBSTACLE_THRESHOLD,
        DSTAR_SIDEPASS_ACTIVATION_MAX_X_M,
        DSTAR_SIDEPASS_ACTIVATION_MIN_X_M,
        DSTAR_SIDEPASS_CLEARANCE_M,
        DSTAR_SIDEPASS_ENABLE,
        DSTAR_SIDEPASS_MAX_ABS_Y_M,
        DSTAR_SIDEPASS_WAYPOINT_FORWARD_PAD_M,
        DSTAR_SIDEPASS_WAYPOINT_TOL_M,
        DSTAR_SIDEPASS_X_BIAS_SCALE,
        DSTAR_REJOIN_FORWARD_PAD_M,
        DSTAR_REJOIN_LATERAL_SCALE,
        DSTAR_REJOIN_WAYPOINT_TOL_M,
        GOAL_TOL,
        GOAL_TRACK_HEADING_GAIN,
        GOAL_TRACK_LOOKAHEAD_M,
        GOAL_TRACK_TURN_GAIN,
        MAX_V,
        MAX_W,
        PATH_TRACK_MIN_FORWARD_FRACTION,
        PATH_TRACK_FLOOR_DISABLE_HEADING_RAD,
        PATH_TRACK_MIN_FORWARD_SPEED_MPS,
        ROBOT_RADIUS,
        SIDEPASS_CONTROL_ALIGN_SLOWDOWN_RAD,
        SIDEPASS_CONTROL_CREEP_SPEED_MPS,
        SIDEPASS_CONTROL_MAX_W_RADPS,
        SIDEPASS_CONTROL_SPEED_MPS,
        SIDEPASS_CONTROL_TURN_GAIN,
        SIDEPASS_LATERAL_PROGRESS_RATIO,
        SIDEPASS_LOST_CANCEL_STEPS,
        SIDEPASS_REJOIN_HEADING_RELEASE_RAD,
        SIDEPASS_REJOIN_MAX_W_RADPS,
        SIDEPASS_REJOIN_SETTLE_DIST_M,
        SIDEPASS_REJOIN_SPEED_MPS,
        SIDEPASS_REJOIN_TRANSITION_STEPS,
        TEB_ENABLE,
        TRACKING_REFERENCE_LOOKAHEAD_STEPS,
        TRACKER_CROSSTRACK_RESET_M,
    )
    from ..control.lqr_tracker import LQITracker
    from ..localization.pose_fusion import wrap_angle

from .dstar_lite import DStarLitePlanner
from .global_path_smoother import GlobalPathSmoother
from .teb_local_planner import TEBLocalPlanner
from .trajectory_utils import (
    TrajectorySample,
    generate_timed_trajectory,
    sample_trajectory_reference,
    tracking_error_robot_frame,
)
from .velocity_profiler import VelocityProfiler
Obstacle = Dict[str, float]
Pose = Sequence[float]
Point2D = Tuple[float, float]


@dataclass
class NavigationStepResult:
    pose: np.ndarray
    goal_xy: np.ndarray
    local_goal_xy: np.ndarray
    global_path: List[Point2D]
    local_path: List[Point2D]
    planned_trajectory: List[TrajectorySample]
    v_plan: float
    w_plan: float
    v_cmd: float
    w_cmd: float
    distance_to_goal: float
    trajectory_clearance_m: float
    trajectory_feasible: bool
    risk_state: str
    replanned: bool


@dataclass
class NavigationStack:
    dt: float = CONTROL_DT
    goal_tol: float = GOAL_TOL
    robot_radius: float = ROBOT_RADIUS
    target_lookahead_m: float = GOAL_TRACK_LOOKAHEAD_M
    velocity_profiler: VelocityProfiler = field(default_factory=VelocityProfiler)
    lqi_tracker: LQITracker = field(default_factory=LQITracker)
    teb_local_planner: TEBLocalPlanner = field(default_factory=TEBLocalPlanner)
    map_fusion: PerceptionMapFusion = field(default_factory=PerceptionMapFusion)
    dstar_planner: Optional[DStarLitePlanner] = None
    global_path_smoother: Optional[GlobalPathSmoother] = None

    def __post_init__(self):
        self._last_goal: Optional[Tuple[float, float]] = None
        self._last_obstacle_signature: Tuple = ()
        self._last_crosstrack_sign = 0
        self._sidepass_state: Optional[Dict[str, object]] = None
        self._post_sidepass_state: Optional[Dict[str, object]] = None
        if DSTAR_ENABLE:
            self.dstar_planner = DStarLitePlanner(
                self.map_fusion.planning_costmap,
                obstacle_threshold=DSTAR_OBSTACLE_THRESHOLD,
            )
        if self.global_path_smoother is None:
            self.global_path_smoother = GlobalPathSmoother(
                self.map_fusion.planning_costmap,
                obstacle_threshold=DSTAR_OBSTACLE_THRESHOLD,
            )

    def reset(self):
        self._last_goal = None
        self._last_obstacle_signature = ()
        self._last_crosstrack_sign = 0
        self._sidepass_state = None
        self._post_sidepass_state = None
        self.velocity_profiler.reset()
        self.lqi_tracker.reset()
        if self.dstar_planner is not None:
            self.dstar_planner.reset()

    def reset_tracking_controller(self, reset_velocity: bool = False):
        self._last_crosstrack_sign = 0
        self.lqi_tracker.reset_integrator()
        if reset_velocity:
            self.velocity_profiler.reset()

    def reset_guidance_state(self, reset_velocity: bool = True):
        self.reset_tracking_controller(reset_velocity=reset_velocity)
        self._sidepass_state = None
        self._post_sidepass_state = None
        self._last_obstacle_signature = ()

    def _normalize_goal(self, goal_xy: Sequence[float]) -> np.ndarray:
        goal = np.asarray(goal_xy, dtype=np.float64).reshape(-1)
        if goal.size != 2:
            raise ValueError("goal_xy must contain exactly two values.")
        return goal

    def _goal_changed(self, goal_xy: np.ndarray) -> bool:
        goal_key = (round(float(goal_xy[0]), 3), round(float(goal_xy[1]), 3))
        changed = goal_key != self._last_goal
        self._last_goal = goal_key
        return changed

    def _obstacle_signature(self, obstacles: Sequence[Obstacle]) -> Tuple:
        sig = []
        for obs in obstacles:
            sig.append(
                (
                    int(obs.get("track_id", -1)),
                    round(float(obs.get("x", 0.0)), 2),
                    round(float(obs.get("y", 0.0)), 2),
                    round(float(obs.get("r", 0.0)), 2),
                )
            )
        return tuple(sorted(sig))

    def _should_refresh_guidance(self, goal_xy: np.ndarray, obstacles: Sequence[Obstacle]) -> bool:
        goal_changed = self._goal_changed(goal_xy)
        obstacle_signature = self._obstacle_signature(obstacles)
        changed = obstacle_signature != self._last_obstacle_signature
        self._last_obstacle_signature = obstacle_signature
        return bool(goal_changed or changed)

    def _distance_to_goal(self, pose: Pose, goal_xy: np.ndarray) -> float:
        return float(math.hypot(goal_xy[0] - pose[0], goal_xy[1] - pose[1]))

    def _close_goal_command(self, pose: Pose, goal_xy: np.ndarray) -> Tuple[float, float]:
        dx = float(goal_xy[0] - pose[0])
        dy = float(goal_xy[1] - pose[1])
        rho = float(math.hypot(dx, dy))
        heading = math.atan2(dy, dx)
        heading_err = float(wrap_angle(heading - pose[2]))

        if rho <= self.goal_tol:
            self.velocity_profiler.reset()
            return 0.0, 0.0

        if rho <= CLOSE_GOAL_DOCK_DIST_M:
            v_cap = CLOSE_GOAL_DOCK_SPEED_MPS
            v_ref = min(v_cap, 0.45 * rho) * max(0.0, math.cos(heading_err))
        else:
            v_cap = CLOSE_GOAL_MAX_SPEED_MPS
            v_ref = min(v_cap, 0.70 * rho) * max(0.0, math.cos(heading_err))

        heading_scale = float(
            np.clip((rho - self.goal_tol) / max(CLOSE_GOAL_SWITCH_DIST_M - self.goal_tol, 1e-6), 0.0, 1.0)
        )
        if rho <= CLOSE_GOAL_DOCK_DIST_M:
            w_limit = min(MAX_W, 0.45 * heading_scale)
            w_ref = float(np.clip(1.2 * heading_err * heading_scale, -w_limit, w_limit))
        else:
            w_limit = min(MAX_W, 0.65 * heading_scale)
            w_ref = float(np.clip(1.4 * heading_err * heading_scale, -w_limit, w_limit))
        return self.velocity_profiler.update(v_ref, w_ref, self.dt)

    def _speed_floor(self, v_ref: float, heading_err: float) -> float:
        abs_heading_err = abs(float(heading_err))
        disable_heading = max(float(PATH_TRACK_FLOOR_DISABLE_HEADING_RAD), 1e-3)
        if abs_heading_err >= disable_heading:
            return 0.0
        align_scale = max(0.0, 1.0 - abs_heading_err / disable_heading)
        heading_factor = math.cos(min(abs_heading_err, math.pi / 2.0)) ** 2
        absolute_floor = PATH_TRACK_MIN_FORWARD_SPEED_MPS * align_scale
        relative_floor = PATH_TRACK_MIN_FORWARD_FRACTION * v_ref * align_scale * heading_factor
        floor_speed = max(absolute_floor, relative_floor)
        if floor_speed <= 1e-6:
            return 0.0
        return float(np.clip(floor_speed, 0.0, min(MAX_V, max(v_ref, 0.0))))

    def _enforce_forward_motion(self, v_cmd: float, w_cmd: float, v_floor: float) -> Tuple[float, float]:
        if v_floor <= 0.0 or v_cmd >= v_floor:
            return v_cmd, w_cmd
        self.velocity_profiler.v = float(v_floor)
        self.velocity_profiler.a_v = max(0.0, float(self.velocity_profiler.a_v))
        return float(v_floor), w_cmd

    def _straight_reference_path(self, pose_xy: np.ndarray, goal_xy: np.ndarray, samples: int = 12) -> List[Point2D]:
        path: List[Point2D] = []
        for alpha in np.linspace(0.0, 1.0, samples):
            pt = (1.0 - alpha) * pose_xy + alpha * goal_xy
            path.append((float(pt[0]), float(pt[1])))
        return path

    @staticmethod
    def _path_length(path: Sequence[Point2D]) -> float:
        if len(path) < 2:
            return 0.0
        return float(
            sum(
                math.hypot(path[idx][0] - path[idx - 1][0], path[idx][1] - path[idx - 1][1])
                for idx in range(1, len(path))
            )
        )

    def _clip_world_point(self, point_xy: np.ndarray) -> np.ndarray:
        bounds = self.map_fusion.planning_costmap.bounds
        margin = 2.0 * bounds.resolution_m
        return np.array(
            [
                float(np.clip(point_xy[0], bounds.xmin + margin, bounds.xmax - margin)),
                float(np.clip(point_xy[1], bounds.ymin + margin, bounds.ymax - margin)),
            ],
            dtype=np.float64,
        )

    def _plan_world_path(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        changed_cells,
    ) -> List[Point2D]:
        if self.dstar_planner is None:
            return self._straight_reference_path(start_xy, goal_xy)
        result = self.dstar_planner.plan_world(
            start_xy=start_xy,
            goal_xy=goal_xy,
            changed_cells=changed_cells,
        )
        if result.reachable and result.path_world:
            return [(float(x), float(y)) for x, y in result.path_world]
        return []

    def _sidepass_obstacle_candidate(self, obstacles: Sequence[Obstacle]) -> Optional[Obstacle]:
        static_candidates = []
        for obs in obstacles:
            if bool(obs.get("dynamic", False)):
                continue
            x_robot = float(obs.get("x_robot", 999.0))
            y_robot = float(obs.get("y_robot", 999.0))
            if not (DSTAR_SIDEPASS_ACTIVATION_MIN_X_M <= x_robot <= DSTAR_SIDEPASS_ACTIVATION_MAX_X_M):
                continue
            if abs(y_robot) > DSTAR_SIDEPASS_MAX_ABS_Y_M:
                continue
            if not bool(obs.get("planning_relevant", True)):
                continue
            if not bool(obs.get("in_danger_zone", False)) and float(obs.get("risk_weight", 0.0)) < 0.70:
                continue
            static_candidates.append(obs)
        if not static_candidates:
            return None
        return min(static_candidates, key=lambda obs: float(obs.get("x_robot", 999.0)))

    def _build_sidepass_waypoint(
        self,
        pose_xy: np.ndarray,
        goal_xy: np.ndarray,
        obstacle: Obstacle,
        side_sign: float,
    ) -> np.ndarray:
        obstacle_center = np.array(
            [float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))],
            dtype=np.float64,
        )
        approach = goal_xy - pose_xy
        approach_norm = float(np.linalg.norm(approach))
        if approach_norm <= 1e-6:
            approach_dir = np.array([1.0, 0.0], dtype=np.float64)
        else:
            approach_dir = approach / approach_norm
        lateral_dir = np.array([-approach_dir[1], approach_dir[0]], dtype=np.float64)
        stand_off = float(obstacle.get("r_eff", obstacle.get("r", 0.10))) + DSTAR_SIDEPASS_CLEARANCE_M
        waypoint = (
            obstacle_center
            + side_sign * lateral_dir * stand_off
            + approach_dir * DSTAR_SIDEPASS_WAYPOINT_FORWARD_PAD_M
        )
        return self._clip_world_point(waypoint)

    def _build_rejoin_waypoint(
        self,
        pose_xy: np.ndarray,
        goal_xy: np.ndarray,
        obstacle: Obstacle,
        side_sign: float,
    ) -> np.ndarray:
        obstacle_center = np.array(
            [float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))],
            dtype=np.float64,
        )
        approach = goal_xy - pose_xy
        approach_norm = float(np.linalg.norm(approach))
        if approach_norm <= 1e-6:
            approach_dir = np.array([1.0, 0.0], dtype=np.float64)
        else:
            approach_dir = approach / approach_norm
        lateral_dir = np.array([-approach_dir[1], approach_dir[0]], dtype=np.float64)
        forward_bias_m = max(0.0, (DSTAR_SIDEPASS_X_BIAS_SCALE - 1.0) * float(obstacle.get("x_robot", 0.0)))
        obstacle_center = obstacle_center + approach_dir * forward_bias_m
        stand_off = float(obstacle.get("r_eff", obstacle.get("r", 0.10))) + DSTAR_SIDEPASS_CLEARANCE_M
        waypoint = (
            obstacle_center
            + side_sign * lateral_dir * (stand_off * DSTAR_REJOIN_LATERAL_SCALE)
            + approach_dir * DSTAR_REJOIN_FORWARD_PAD_M
        )
        return self._clip_world_point(waypoint)

    def _merge_paths(self, first: Sequence[Point2D], second: Sequence[Point2D]) -> List[Point2D]:
        if not first:
            return list(second)
        if not second:
            return list(first)
        if first[-1] == second[0]:
            return list(first) + list(second[1:])
        return list(first) + list(second)

    def _update_sidepass_progress(self, pose_xy: np.ndarray, obstacles: Sequence[Obstacle]) -> None:
        if self._sidepass_state is None:
            return
        stage = str(self._sidepass_state.get("stage", "waypoint"))
        waypoint_xy = np.asarray(self._sidepass_state["waypoint_xy"], dtype=np.float64)
        rejoin_waypoint_xy = np.asarray(
            self._sidepass_state.get("rejoin_waypoint_xy", self._sidepass_state["waypoint_xy"]),
            dtype=np.float64,
        )
        track_id = int(self._sidepass_state.get("track_id", -1))
        obstacle_xy = np.asarray(self._sidepass_state.get("obstacle_xy", waypoint_xy), dtype=np.float64)
        lateral_dir = np.asarray(self._sidepass_state.get("lateral_dir", [0.0, 1.0]), dtype=np.float64)
        side_sign = float(self._sidepass_state.get("side_sign", 1.0))
        lateral_clearance_m = float(
            self._sidepass_state.get("lateral_clearance_m", DSTAR_SIDEPASS_WAYPOINT_TOL_M)
        )
        track_found = False
        obstacle_behind_robot = False
        for obs in obstacles:
            if int(obs.get("track_id", -9999)) == track_id:
                track_found = True
                obstacle_behind_robot = float(obs.get("x_robot", 999.0)) < 0.0
                break

        if not track_found:
            lost_frames = int(self._sidepass_state.get("lost_frames", 0)) + 1
            self._sidepass_state["lost_frames"] = lost_frames
            if lost_frames >= int(SIDEPASS_LOST_CANCEL_STEPS):
                self._sidepass_state = None
            return
        self._sidepass_state["lost_frames"] = 0

        if stage == "waypoint":
            lateral_progress_m = side_sign * float(np.dot(pose_xy - obstacle_xy, lateral_dir))
            if (
                float(np.linalg.norm(pose_xy - waypoint_xy)) <= DSTAR_SIDEPASS_WAYPOINT_TOL_M
                or lateral_progress_m >= SIDEPASS_LATERAL_PROGRESS_RATIO * lateral_clearance_m
                or obstacle_behind_robot
            ):
                self._sidepass_state["stage"] = "rejoin"
                stage = "rejoin"

        if stage == "rejoin":
            if float(np.linalg.norm(pose_xy - rejoin_waypoint_xy)) <= DSTAR_REJOIN_WAYPOINT_TOL_M:
                self._sidepass_state["stage"] = "goal"

    def _sidepass_completed(self) -> bool:
        if self._sidepass_state is None:
            return False
        return str(self._sidepass_state.get("stage", "waypoint")) == "goal"

    def _sidepass_stage_target(self, goal_xy: np.ndarray) -> np.ndarray:
        if self._sidepass_state is None:
            return np.asarray(goal_xy, dtype=np.float64)
        stage = str(self._sidepass_state.get("stage", "waypoint"))
        if stage == "waypoint":
            return np.asarray(self._sidepass_state["waypoint_xy"], dtype=np.float64)
        if stage == "rejoin":
            return np.asarray(
                self._sidepass_state.get("rejoin_waypoint_xy", self._sidepass_state["waypoint_xy"]),
                dtype=np.float64,
            )
        return np.asarray(goal_xy, dtype=np.float64)

    def _sidepass_direct_command(
        self,
        pose: Pose,
        target_xy: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        pose_arr = np.asarray(pose, dtype=np.float64)
        pose_xy = pose_arr[:2]
        dx = float(target_xy[0] - pose_xy[0])
        dy = float(target_xy[1] - pose_xy[1])
        target_dist = float(math.hypot(dx, dy))
        target_heading = float(math.atan2(dy, dx))
        heading_err = float(wrap_angle(target_heading - pose_arr[2]))

        rel_target = tracking_error_robot_frame(
            pose_arr,
            np.array([float(target_xy[0]), float(target_xy[1]), target_heading], dtype=np.float64),
        )
        target_x_rf = float(rel_target[0])
        heading_scale = math.cos(min(abs(heading_err), math.pi / 2.0)) ** 2

        cruise_speed = float(
            np.clip(max(SIDEPASS_CONTROL_SPEED_MPS * 0.6, 0.85 * target_dist), 0.0, SIDEPASS_CONTROL_SPEED_MPS)
        )
        if abs(heading_err) >= SIDEPASS_CONTROL_ALIGN_SLOWDOWN_RAD:
            v_ref = SIDEPASS_CONTROL_CREEP_SPEED_MPS
        else:
            v_ref = float(
                np.clip(cruise_speed * max(0.45, heading_scale), SIDEPASS_CONTROL_CREEP_SPEED_MPS, SIDEPASS_CONTROL_SPEED_MPS)
            )
        if target_x_rf < -0.02:
            v_ref = min(v_ref, SIDEPASS_CONTROL_CREEP_SPEED_MPS)

        w_ref = float(
            np.clip(
                SIDEPASS_CONTROL_TURN_GAIN * heading_err,
                -SIDEPASS_CONTROL_MAX_W_RADPS,
                SIDEPASS_CONTROL_MAX_W_RADPS,
            )
        )

        v_cmd, w_cmd = self.velocity_profiler.update(v_ref, w_ref, self.dt)
        if target_dist > DSTAR_SIDEPASS_WAYPOINT_TOL_M and target_x_rf >= -0.02:
            v_cmd = max(v_cmd, min(v_ref, SIDEPASS_CONTROL_CREEP_SPEED_MPS))
        v_cmd = float(np.clip(v_cmd, 0.0, SIDEPASS_CONTROL_SPEED_MPS))
        w_cmd = float(np.clip(w_cmd, -SIDEPASS_CONTROL_MAX_W_RADPS, SIDEPASS_CONTROL_MAX_W_RADPS))
        return v_ref, w_ref, v_cmd, w_cmd

    def _start_post_sidepass_transition(
        self,
        pose: Pose,
        goal_xy: np.ndarray,
        changed_cells,
    ) -> None:
        pose_arr = np.asarray(pose, dtype=np.float64)
        pose_xy = pose_arr[:2]
        distance_to_goal = self._distance_to_goal(pose_arr, goal_xy)
        settle_dist = float(np.clip(min(SIDEPASS_REJOIN_SETTLE_DIST_M, 0.6 * distance_to_goal), 0.0, distance_to_goal))
        if settle_dist <= 1e-3:
            self._post_sidepass_state = None
            return

        heading_unit = np.array(
            [math.cos(float(pose_arr[2])), math.sin(float(pose_arr[2]))],
            dtype=np.float64,
        )
        anchor_xy = self._clip_world_point(pose_xy + heading_unit * settle_dist)
        if float(np.linalg.norm(anchor_xy - pose_xy)) <= 0.05:
            self._post_sidepass_state = None
            return

        path_anchor_to_goal = self._plan_world_path(anchor_xy, goal_xy, changed_cells)
        if len(path_anchor_to_goal) < 2:
            path_anchor_to_goal = self._straight_reference_path(anchor_xy, goal_xy, samples=8)

        self._post_sidepass_state = {
            "anchor_xy": anchor_xy,
            "path_anchor_to_goal": list(path_anchor_to_goal),
            "steps_remaining": int(SIDEPASS_REJOIN_TRANSITION_STEPS),
        }

    def _update_post_sidepass_progress(self, pose: Pose, goal_xy: np.ndarray) -> None:
        if self._post_sidepass_state is None:
            return

        pose_arr = np.asarray(pose, dtype=np.float64)
        pose_xy = pose_arr[:2]
        anchor_xy = np.asarray(self._post_sidepass_state["anchor_xy"], dtype=np.float64)
        steps_remaining = int(self._post_sidepass_state.get("steps_remaining", 0))

        heading_to_goal = float(math.atan2(goal_xy[1] - pose_arr[1], goal_xy[0] - pose_arr[0]))
        heading_err = abs(float(wrap_angle(heading_to_goal - pose_arr[2])))
        anchor_reached = float(np.linalg.norm(pose_xy - anchor_xy)) <= DSTAR_SIDEPASS_WAYPOINT_TOL_M

        if steps_remaining <= 0 or anchor_reached or heading_err <= SIDEPASS_REJOIN_HEADING_RELEASE_RAD:
            self._post_sidepass_state = None
            return

        self._post_sidepass_state["steps_remaining"] = steps_remaining - 1

    def _post_sidepass_reference_path(
        self,
        pose_xy: np.ndarray,
        goal_xy: np.ndarray,
        changed_cells,
    ) -> List[Point2D]:
        if self._post_sidepass_state is None:
            return []

        anchor_xy = np.asarray(self._post_sidepass_state["anchor_xy"], dtype=np.float64)
        current_leg = self._plan_world_path(pose_xy, anchor_xy, changed_cells)
        if len(current_leg) < 2:
            current_leg = self._straight_reference_path(pose_xy, anchor_xy, samples=6)

        anchor_to_goal = self._plan_world_path(anchor_xy, goal_xy, None)
        if len(anchor_to_goal) < 2:
            anchor_to_goal = list(self._post_sidepass_state.get("path_anchor_to_goal", []))
        if len(anchor_to_goal) < 2:
            anchor_to_goal = self._straight_reference_path(anchor_xy, goal_xy, samples=8)

        return self._merge_paths(current_leg, anchor_to_goal)

    def _sidepass_reference_path(
        self,
        pose_xy: np.ndarray,
        goal_xy: np.ndarray,
        changed_cells,
    ) -> List[Point2D]:
        if self._sidepass_state is None:
            return []

        stage = str(self._sidepass_state.get("stage", "waypoint"))
        waypoint_xy = np.asarray(self._sidepass_state["waypoint_xy"], dtype=np.float64)
        rejoin_waypoint_xy = np.asarray(
            self._sidepass_state.get("rejoin_waypoint_xy", self._sidepass_state["waypoint_xy"]),
            dtype=np.float64,
        )

        if stage == "waypoint":
            current_leg = self._plan_world_path(pose_xy, waypoint_xy, changed_cells)
            if len(current_leg) < 2:
                current_leg = self._straight_reference_path(pose_xy, waypoint_xy, samples=8)
            merged = self._merge_paths(current_leg, self._sidepass_state.get("path_waypoint_to_rejoin", []))
            merged = self._merge_paths(merged, self._sidepass_state.get("path_rejoin_to_goal", []))
            return merged

        if stage == "rejoin":
            current_leg = self._plan_world_path(pose_xy, rejoin_waypoint_xy, changed_cells)
            if len(current_leg) < 2:
                current_leg = self._straight_reference_path(pose_xy, rejoin_waypoint_xy, samples=8)
            merged = self._merge_paths(current_leg, self._sidepass_state.get("path_rejoin_to_goal", []))
            return merged

        direct_path = self._plan_world_path(pose_xy, goal_xy, changed_cells)
        if len(direct_path) >= 2:
            return direct_path
        return self._straight_reference_path(pose_xy, goal_xy)

    def _maybe_choose_sidepass(
        self,
        pose_xy: np.ndarray,
        goal_xy: np.ndarray,
        obstacles: Sequence[Obstacle],
        changed_cells,
    ) -> Optional[Dict[str, object]]:
        if not DSTAR_SIDEPASS_ENABLE:
            return None
        obstacle = self._sidepass_obstacle_candidate(obstacles)
        if obstacle is None:
            return None

        candidates: List[Dict[str, object]] = []
        for side_sign in (-1.0, 1.0):
            waypoint = self._build_sidepass_waypoint(pose_xy, goal_xy, obstacle, side_sign)
            rejoin_waypoint = self._build_rejoin_waypoint(pose_xy, goal_xy, obstacle, side_sign)
            first_path = self._plan_world_path(pose_xy, waypoint, changed_cells)
            if len(first_path) < 2:
                continue
            second_path = self._plan_world_path(waypoint, rejoin_waypoint, None)
            if len(second_path) < 2:
                continue
            third_path = self._plan_world_path(rejoin_waypoint, goal_xy, None)
            if len(third_path) < 2:
                continue
            merged = self._merge_paths(first_path, second_path)
            merged = self._merge_paths(merged, third_path)
            candidates.append(
                {
                    "track_id": int(obstacle.get("track_id", -1)),
                    "obstacle_xy": np.array(
                        [float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))],
                        dtype=np.float64,
                    ),
                    "waypoint_xy": waypoint,
                    "rejoin_waypoint_xy": rejoin_waypoint,
                    "path_to_waypoint": list(first_path),
                    "path_waypoint_to_rejoin": list(second_path),
                    "path_rejoin_to_goal": list(third_path),
                    "side_sign": side_sign,
                    "lateral_dir": np.array(
                        [
                            -float((goal_xy - pose_xy)[1]) / max(float(np.linalg.norm(goal_xy - pose_xy)), 1e-6),
                            float((goal_xy - pose_xy)[0]) / max(float(np.linalg.norm(goal_xy - pose_xy)), 1e-6),
                        ],
                        dtype=np.float64,
                    ),
                    "lateral_clearance_m": float(
                        obstacle.get("r_eff", obstacle.get("r", 0.10))
                    ) + DSTAR_SIDEPASS_CLEARANCE_M,
                    "path": merged,
                    "path_length": self._path_length(merged),
                    "stage": "waypoint",
                }
            )

        if not candidates:
            return None
        return min(candidates, key=lambda item: float(item["path_length"]))

    def _global_reference_path(
        self,
        pose: Pose,
        goal_xy: np.ndarray,
        obstacles: Sequence[Obstacle],
    ) -> List[Point2D]:
        pose_arr = np.asarray(pose, dtype=np.float64)
        pose_xy = pose_arr[:2]
        if self.dstar_planner is None:
            return self._straight_reference_path(pose_xy, goal_xy)

        fused_update = self.map_fusion.fuse_obstacles(obstacles)
        if self._post_sidepass_state is not None:
            self._update_post_sidepass_progress(pose_arr, goal_xy)

        if self._sidepass_state is not None:
            self._update_sidepass_progress(pose_xy, obstacles)
            if self._sidepass_state is not None and self._sidepass_completed():
                self._sidepass_state = None
                self._start_post_sidepass_transition(pose_arr, goal_xy, fused_update.changed_cells)

        if self._sidepass_state is None:
            new_sidepass = self._maybe_choose_sidepass(
                pose_xy,
                goal_xy,
                obstacles,
                fused_update.changed_cells,
            )
            if new_sidepass is not None:
                self._post_sidepass_state = None
                self._sidepass_state = new_sidepass

        if self._sidepass_state is not None:
            return self._sidepass_reference_path(pose_xy, goal_xy, fused_update.changed_cells)

        if self._post_sidepass_state is not None:
            transition_path = self._post_sidepass_reference_path(
                pose_xy,
                goal_xy,
                fused_update.changed_cells,
            )
            if len(transition_path) >= 2:
                return transition_path

        direct_path = self._plan_world_path(pose_xy, goal_xy, fused_update.changed_cells)
        if len(direct_path) >= 2:
            return direct_path
        return self._straight_reference_path(pose_xy, goal_xy)

    def _postprocess_global_path(
        self,
        raw_path: Sequence[Point2D],
        pose_xy: np.ndarray,
        goal_xy: np.ndarray,
    ) -> List[Point2D]:
        if len(raw_path) < 2 or self.global_path_smoother is None:
            return list(raw_path)
        smoothed_path = self.global_path_smoother.smooth(
            raw_path,
            start_xy=pose_xy,
            goal_xy=goal_xy,
        )
        if len(smoothed_path) >= 2:
            return smoothed_path
        return list(raw_path)

    def step(
        self,
        pose: Pose,
        goal_xy: Sequence[float],
        obstacles: Sequence[Obstacle],
        global_path: Optional[Sequence[Sequence[float]]] = None,
    ) -> NavigationStepResult:
        pose_arr = np.asarray(pose, dtype=np.float64)
        goal = self._normalize_goal(goal_xy)
        refreshed = self._should_refresh_guidance(goal, obstacles)
        distance_to_goal = self._distance_to_goal(pose_arr, goal)

        if distance_to_goal <= self.goal_tol:
            self.velocity_profiler.reset()
            return NavigationStepResult(
                pose=pose_arr,
                goal_xy=goal,
                local_goal_xy=goal.copy(),
                global_path=[],
                local_path=[],
                planned_trajectory=[],
                v_plan=0.0,
                w_plan=0.0,
                v_cmd=0.0,
                w_cmd=0.0,
                distance_to_goal=distance_to_goal,
                trajectory_clearance_m=float("inf"),
                trajectory_feasible=True,
                risk_state="GOAL",
                replanned=refreshed,
            )

        if distance_to_goal <= CLOSE_GOAL_SWITCH_DIST_M:
            v_cmd, w_cmd = self._close_goal_command(pose_arr, goal)
            close_path = self._straight_reference_path(pose_arr[:2], goal)
            close_trajectory = generate_timed_trajectory(
                close_path,
                nominal_speed=max(v_cmd, 0.05),
                fallback_heading=float(math.atan2(goal[1] - pose_arr[1], goal[0] - pose_arr[0])),
            )
            return NavigationStepResult(
                pose=pose_arr,
                goal_xy=goal,
                local_goal_xy=goal.copy(),
                global_path=close_path,
                local_path=close_path,
                planned_trajectory=close_trajectory,
                v_plan=v_cmd,
                w_plan=w_cmd,
                v_cmd=v_cmd,
                w_cmd=w_cmd,
                distance_to_goal=distance_to_goal,
                trajectory_clearance_m=float("inf"),
                trajectory_feasible=True,
                risk_state="CLOSE",
                replanned=refreshed,
            )

        pose_xy = pose_arr[:2]
        raw_reference_path = (
            [(float(pt[0]), float(pt[1])) for pt in global_path]
            if global_path is not None and len(global_path) >= 2
            else self._global_reference_path(pose_arr, goal, obstacles)
        )
        sidepass_active = self._sidepass_state is not None
        post_sidepass_active = self._post_sidepass_state is not None and not sidepass_active
        has_danger_obstacle = any(bool(obs.get("planning_relevant", False)) for obs in obstacles)
        reference_path = (
            list(raw_reference_path)
            if (sidepass_active or post_sidepass_active)
            else self._postprocess_global_path(raw_reference_path, pose_xy, goal)
        )

        if TEB_ENABLE and not sidepass_active:
            teb_plan = self.teb_local_planner.plan(
                pose=pose_arr,
                goal_xy=goal,
                global_path=reference_path,
                obstacles=obstacles,
            )
            local_goal = teb_plan.local_goal_xy
            goal_heading = teb_plan.desired_heading
            heading_err = float(wrap_angle(goal_heading - pose_arr[2]))
            v_ref = teb_plan.v_ref
            w_ref = teb_plan.w_ref
            if post_sidepass_active:
                v_ref = min(v_ref, SIDEPASS_REJOIN_SPEED_MPS)
                w_ref = float(np.clip(w_ref, -SIDEPASS_REJOIN_MAX_W_RADPS, SIDEPASS_REJOIN_MAX_W_RADPS))
                risk_state = "REJOIN"
            else:
                risk_state = "TEB"
            global_path_out = list(reference_path)
            local_path_out = list(teb_plan.local_path)
            trajectory_clearance_m = float(teb_plan.min_clearance_m)
            trajectory_feasible = bool(teb_plan.feasible)
        elif sidepass_active:
            self._last_crosstrack_sign = 0
            self.lqi_tracker.reset_integrator()
            local_path_out = list(reference_path)
            target_xy = self._sidepass_stage_target(goal)
            goal_heading = float(math.atan2(target_xy[1] - pose_xy[1], target_xy[0] - pose_xy[0]))
            v_ref, w_ref, v_cmd, w_cmd = self._sidepass_direct_command(
                pose=pose_arr,
                target_xy=target_xy,
            )
            risk_state = "SIDEPASS"
            global_path_out = list(reference_path)
            trajectory_clearance_m = float("inf")
            trajectory_feasible = True
            planned_trajectory = generate_timed_trajectory(
                local_path_out,
                nominal_speed=max(v_ref, SIDEPASS_CONTROL_CREEP_SPEED_MPS),
                fallback_heading=goal_heading,
            )
            return NavigationStepResult(
                pose=pose_arr,
                goal_xy=goal,
                local_goal_xy=np.asarray(target_xy, dtype=np.float64),
                global_path=global_path_out,
                local_path=local_path_out,
                planned_trajectory=planned_trajectory,
                v_plan=float(v_ref),
                w_plan=float(w_ref),
                v_cmd=float(v_cmd),
                w_cmd=float(w_cmd),
                distance_to_goal=distance_to_goal,
                trajectory_clearance_m=trajectory_clearance_m,
                trajectory_feasible=trajectory_feasible,
                risk_state=risk_state,
                replanned=refreshed,
            )
        else:
            goal_vec = goal - pose_xy
            goal_heading = float(math.atan2(goal_vec[1], goal_vec[0]))
            heading_err = float(wrap_angle(goal_heading - pose_arr[2]))
            local_step = min(self.target_lookahead_m, distance_to_goal)
            goal_dir = goal_vec / max(float(np.linalg.norm(goal_vec)), 1e-6)
            local_goal = pose_xy + local_step * goal_dir

            heading_scale = max(0.55, math.cos(min(abs(heading_err), math.pi / 2.0)) ** 2)
            v_ref = float(np.clip(min(MAX_V, max(0.12, distance_to_goal)) * heading_scale, 0.10, MAX_V))
            w_ref = float(np.clip(GOAL_TRACK_HEADING_GAIN * GOAL_TRACK_TURN_GAIN * heading_err, -MAX_W, MAX_W))
            risk_state = "TRACK"
            global_path_out = reference_path
            local_path_out = self._straight_reference_path(pose_xy, local_goal, samples=8)
            trajectory_clearance_m = float("inf")
            trajectory_feasible = True

        planned_trajectory = generate_timed_trajectory(
            local_path_out,
            nominal_speed=v_ref,
            fallback_heading=goal_heading,
        )
        ref_pose, ref_u, _ = sample_trajectory_reference(
            current_pose=pose_arr,
            trajectory=planned_trajectory,
            lookahead_time_s=float(
                self.dt * (1 if (sidepass_active or post_sidepass_active) else TRACKING_REFERENCE_LOOKAHEAD_STEPS)
            ),
            fallback_heading=goal_heading,
        )
        local_goal = np.asarray(ref_pose[:2], dtype=np.float64)
        heading_err = float(wrap_angle(float(ref_pose[2]) - pose_arr[2]))
        v_ref = float(ref_u[0])
        w_ref = float(ref_u[1])
        if post_sidepass_active:
            v_ref = min(v_ref, SIDEPASS_REJOIN_SPEED_MPS)
            w_ref = float(np.clip(w_ref, -SIDEPASS_REJOIN_MAX_W_RADPS, SIDEPASS_REJOIN_MAX_W_RADPS))
        err_rf = tracking_error_robot_frame(pose_arr, ref_pose)
        ey = float(err_rf[1])
        if ey > TRACKER_CROSSTRACK_RESET_M:
            crosstrack_sign = 1
        elif ey < -TRACKER_CROSSTRACK_RESET_M:
            crosstrack_sign = -1
        else:
            crosstrack_sign = 0

        if (
            crosstrack_sign != 0
            and self._last_crosstrack_sign != 0
            and crosstrack_sign != self._last_crosstrack_sign
        ):
            self.lqi_tracker.reset_integrator()
        if crosstrack_sign != 0:
            self._last_crosstrack_sign = crosstrack_sign

        v_lqr, w_lqr, _ = self.lqi_tracker.compute_control(
            err_robot_frame=err_rf,
            v_ref=v_ref,
            w_ref=w_ref,
            dt=self.dt,
        )
        if post_sidepass_active:
            v_lqr = min(v_lqr, SIDEPASS_REJOIN_SPEED_MPS)
            w_lqr = float(np.clip(w_lqr, -SIDEPASS_REJOIN_MAX_W_RADPS, SIDEPASS_REJOIN_MAX_W_RADPS))
        elif not has_danger_obstacle:
            w_lqr = float(np.clip(w_lqr, -CORRIDOR_GUIDANCE_MAX_W_RADPS, CORRIDOR_GUIDANCE_MAX_W_RADPS))

        v_floor = self._speed_floor(v_ref, heading_err)
        v_target = max(v_lqr, v_floor)
        v_cmd, w_cmd = self.velocity_profiler.update(v_target, w_lqr, self.dt)
        if post_sidepass_active:
            v_cmd = min(v_cmd, SIDEPASS_REJOIN_SPEED_MPS)
            w_cmd = float(np.clip(w_cmd, -SIDEPASS_REJOIN_MAX_W_RADPS, SIDEPASS_REJOIN_MAX_W_RADPS))
        elif not has_danger_obstacle:
            w_cmd = float(np.clip(w_cmd, -CORRIDOR_GUIDANCE_MAX_W_RADPS, CORRIDOR_GUIDANCE_MAX_W_RADPS))
            self.velocity_profiler.w = w_cmd
        v_cmd, w_cmd = self._enforce_forward_motion(v_cmd, w_cmd, v_floor)

        return NavigationStepResult(
            pose=pose_arr,
            goal_xy=goal,
            local_goal_xy=np.asarray(local_goal, dtype=np.float64),
            global_path=global_path_out,
            local_path=local_path_out,
            planned_trajectory=planned_trajectory,
            v_plan=float(v_ref),
            w_plan=float(w_ref),
            v_cmd=float(v_cmd),
            w_cmd=float(w_cmd),
            distance_to_goal=distance_to_goal,
            trajectory_clearance_m=trajectory_clearance_m,
            trajectory_feasible=trajectory_feasible,
            risk_state=risk_state,
            replanned=refreshed,
        )
