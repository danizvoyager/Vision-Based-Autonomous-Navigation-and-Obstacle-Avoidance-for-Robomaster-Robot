import argparse
import os
import sys
import time

import numpy as np
import torch

CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
TORCH_CACHE_DIR = os.path.join(CURRENT_DIR, ".cache", "torch")
TORCH_HUB_DIR = os.path.join(TORCH_CACHE_DIR, "hub")

os.makedirs(TORCH_HUB_DIR, exist_ok=True)
os.makedirs(os.path.join(TORCH_HUB_DIR, "checkpoints"), exist_ok=True)

os.environ["TORCH_HOME"] = TORCH_CACHE_DIR
torch.hub.set_dir(TORCH_HUB_DIR)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

try:
    from config import (
        CONN_TYPE,
        CONTROL_DT,
        DANGER_ZONE_FAR_HALF_WIDTH_M,
        DANGER_ZONE_FAR_X_M,
        DANGER_ZONE_NEAR_HALF_WIDTH_M,
        DANGER_ZONE_NEAR_X_M,
        DYNAMIC_MIN_CLOSING_SPEED_MPS,
        DYNAMIC_PATH_INTERSECTION_MARGIN_M,
        NAV_VIS_DEFAULT_ENABLED,
        PERCEPTION_EMERGENCY_DISTANCE_M,
        PERCEPTION_EMERGENCY_HALF_WIDTH_M,
        PERCEPTION_EMERGENCY_STOP_AHEAD_M,
        ROBOT_FOOTPRINT_RADIUS_M,
        STARTUP_PERCEPTION_MAX_SETTLE_S,
        STARTUP_PERCEPTION_MIN_FRAMES,
        STARTUP_PERCEPTION_SETTLE_S,
        STATE_ESTIMATION_ENABLED,
        TARGETS,
    )
    from localization.state_estimator import RobotStateEstimator
    from perception.obstacle_pipeline import ObstaclePerception
    from planning.navigation_stack import NavigationStack
    from robot.robot_interface import RobotInterface
    from robot.robot_io import RoboMasterCamera
    from safety.safety_supervisor import SafetySupervisor
    from robot.sdk_session import RoboMasterSession
    from utils.run_logger import RunLogger
    from visualization.navigation_overlay import CameraOverlayVisualizer, NavigationVisualizer
except ImportError:  # pragma: no cover - package fallback
    from .config import (
        CONN_TYPE,
        CONTROL_DT,
        DANGER_ZONE_FAR_HALF_WIDTH_M,
        DANGER_ZONE_FAR_X_M,
        DANGER_ZONE_NEAR_HALF_WIDTH_M,
        DANGER_ZONE_NEAR_X_M,
        DYNAMIC_MIN_CLOSING_SPEED_MPS,
        DYNAMIC_PATH_INTERSECTION_MARGIN_M,
        NAV_VIS_DEFAULT_ENABLED,
        PERCEPTION_EMERGENCY_DISTANCE_M,
        PERCEPTION_EMERGENCY_HALF_WIDTH_M,
        PERCEPTION_EMERGENCY_STOP_AHEAD_M,
        ROBOT_FOOTPRINT_RADIUS_M,
        STARTUP_PERCEPTION_MAX_SETTLE_S,
        STARTUP_PERCEPTION_MIN_FRAMES,
        STARTUP_PERCEPTION_SETTLE_S,
        STATE_ESTIMATION_ENABLED,
        TARGETS,
    )
    from .localization.state_estimator import RobotStateEstimator
    from .perception.obstacle_pipeline import ObstaclePerception
    from .planning.navigation_stack import NavigationStack
    from .robot.robot_interface import RobotInterface
    from .robot.robot_io import RoboMasterCamera
    from .safety.safety_supervisor import SafetySupervisor
    from .robot.sdk_session import RoboMasterSession
    from .utils.run_logger import RunLogger
    from .visualization.navigation_overlay import CameraOverlayVisualizer, NavigationVisualizer


RISK_IGNORE = "IGNORE"
RISK_LOW = "LOW"
RISK_RISK = "RISK"
RISK_HIGH = "HIGH"
_RISK_WEIGHT = {
    RISK_IGNORE: 0.0,
    RISK_LOW: 0.35,
    RISK_RISK: 0.70,
    RISK_HIGH: 1.0,
}


def _in_danger_zone_robot_frame(x_robot, y_robot):
    if x_robot < DANGER_ZONE_NEAR_X_M or x_robot > DANGER_ZONE_FAR_X_M:
        return False
    x_span = max(DANGER_ZONE_FAR_X_M - DANGER_ZONE_NEAR_X_M, 1e-6)
    alpha = (x_robot - DANGER_ZONE_NEAR_X_M) / x_span
    half_width = (1.0 - alpha) * DANGER_ZONE_NEAR_HALF_WIDTH_M + alpha * DANGER_ZONE_FAR_HALF_WIDTH_M
    return abs(y_robot) <= half_width


def _cross2d(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _segments_intersect(p1, p2, q1, q2):
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    r = p2 - p1
    s = q2 - q1
    denom = _cross2d(r, s)
    qp = q1 - p1
    if abs(denom) <= 1e-9:
        return False
    t = _cross2d(qp, s) / denom
    u = _cross2d(qp, r) / denom
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


def _point_segment_distance(point, seg_a, seg_b):
    point = np.asarray(point, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    seg_b = np.asarray(seg_b, dtype=np.float64)
    seg = seg_b - seg_a
    denom = float(np.dot(seg, seg))
    if denom <= 1e-12:
        return float(np.linalg.norm(point - seg_a))
    alpha = float(np.clip(np.dot(point - seg_a, seg) / denom, 0.0, 1.0))
    proj = seg_a + alpha * seg
    return float(np.linalg.norm(point - proj))


def _segments_min_distance(p1, p2, q1, q2):
    if _segments_intersect(p1, p2, q1, q2):
        return 0.0
    return min(
        _point_segment_distance(p1, q1, q2),
        _point_segment_distance(p2, q1, q2),
        _point_segment_distance(q1, p1, p2),
        _point_segment_distance(q2, p1, p2),
    )


def _dynamic_path_intersects_robot_path(obstacle, pose, goal):
    obs_now = np.array([float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))], dtype=np.float64)
    obs_pred = np.array([float(obstacle.get("pred_x", obstacle.get("x", 0.0))), float(obstacle.get("pred_y", obstacle.get("y", 0.0)))], dtype=np.float64)
    robot_now = np.array([float(pose[0]), float(pose[1])], dtype=np.float64)
    robot_goal = np.array([float(goal[0]), float(goal[1])], dtype=np.float64)
    if _segments_intersect(obs_now, obs_pred, robot_now, robot_goal):
        return True

    pred_dist = _point_segment_distance(obs_pred, robot_now, robot_goal)
    lateral_converging = abs(float(obstacle.get("pred_y_robot", obstacle.get("y_robot", 0.0)))) < abs(
        float(obstacle.get("y_robot", 0.0))
    )
    return bool(lateral_converging and pred_dist <= (DYNAMIC_PATH_INTERSECTION_MARGIN_M + float(obstacle.get("r", 0.0))))


def _classify_obstacle_risk(obstacle, pose, goal):
    obs = dict(obstacle)
    is_dynamic = bool(obs.get("dynamic", False))
    x_robot = float(obs.get("x_robot", obs.get("depth_m", 999.0)))
    y_robot = float(obs.get("y_robot", 0.0))
    pred_x_robot = float(obs.get("pred_x_robot", x_robot))
    pred_y_robot = float(obs.get("pred_y_robot", y_robot))
    closing_speed = float(obs.get("closing_speed_mps", 0.0))
    in_danger_zone = bool(obs.get("in_danger_zone", _in_danger_zone_robot_frame(x_robot, y_robot)))
    predicted_in_danger = _in_danger_zone_robot_frame(pred_x_robot, pred_y_robot) if is_dynamic else False
    path_intersects = _dynamic_path_intersects_robot_path(obs, pose, goal) if is_dynamic else False

    if not is_dynamic:
        if in_danger_zone:
            risk_level = RISK_RISK
        elif bool(obs.get("in_guidance_zone", False)):
            risk_level = RISK_LOW
        else:
            risk_level = RISK_IGNORE
    else:
        moving_away = closing_speed <= 0.0 and abs(pred_y_robot) >= abs(y_robot) and pred_x_robot >= x_robot
        moving_toward = closing_speed >= DYNAMIC_MIN_CLOSING_SPEED_MPS
        if moving_away and not path_intersects and not predicted_in_danger:
            risk_level = RISK_IGNORE
        elif path_intersects or predicted_in_danger:
            risk_level = RISK_HIGH
        elif moving_toward:
            risk_level = RISK_RISK
        else:
            risk_level = RISK_LOW if bool(obs.get("in_guidance_zone", False)) else RISK_IGNORE

    risk_weight = _RISK_WEIGHT[risk_level]
    obs["risk_level"] = risk_level
    obs["risk_weight"] = float(risk_weight)
    obs["risk_cost"] = float(risk_weight)
    obs["predicted_in_danger_zone"] = bool(predicted_in_danger)
    obs["path_intersects_robot"] = bool(path_intersects)
    obs["planning_relevant"] = bool(risk_level in {RISK_RISK, RISK_HIGH})
    return obs


def _score_obstacles(obstacles, pose, goal):
    return [_classify_obstacle_risk(obs, pose, goal) for obs in obstacles]


def _planning_obstacles(obstacles):
    return [
        obs
        for obs in obstacles
        if obs.get("planning_relevant", False)
        or (obs.get("risk_level") == RISK_LOW and obs.get("in_guidance_zone", False))
    ]


def _obstacle_clearance_m(obstacle):
    x_robot = float(obstacle.get("x_robot", obstacle.get("depth_m", 999.0)))
    y_robot = float(obstacle.get("y_robot", 0.0))
    center_distance = float(np.hypot(x_robot, y_robot))
    obstacle_radius = float(obstacle.get("r", 0.0))
    return float(center_distance - obstacle_radius - ROBOT_FOOTPRINT_RADIUS_M)


def _perception_emergency_obstacle(obstacles):
    candidates = [
        obs
        for obs in obstacles
        if (
            (
                0.0 <= float(obs.get("x_robot", obs.get("depth_m", 999.0))) <= PERCEPTION_EMERGENCY_STOP_AHEAD_M
                and abs(float(obs.get("y_robot", 999.0))) <= PERCEPTION_EMERGENCY_HALF_WIDTH_M
            )
            or (
                0.0 <= float(obs.get("x_robot", obs.get("depth_m", 999.0)))
                and _obstacle_clearance_m(obs) <= PERCEPTION_EMERGENCY_DISTANCE_M
            )
        )
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=_obstacle_clearance_m,
    )


def _nearest_perceived_obstacle(obstacles):
    if not obstacles:
        return None

    def obstacle_distance(obs):
        x_robot = float(obs.get("x_robot", obs.get("depth_m", 999.0)))
        y_robot = float(obs.get("y_robot", 0.0))
        return float(np.hypot(x_robot, y_robot))

    return min(obstacles, key=obstacle_distance)


def _visual_status_lines(
    step,
    status,
    raw_detections,
    tracks,
    visible_obstacles,
    planning_obstacles,
    ir_distance_m,
    v_cmd,
    w_cmd,
):
    return [
        f"Planner: {step.risk_state}",
        f"Safety: {status}",
        f"Goal Dist: {step.distance_to_goal:.2f} m",
        f"Cmd: v={v_cmd:.2f} m/s  w={w_cmd:.2f} rad/s",
        (
            f"Traj: clear={step.trajectory_clearance_m:.2f} m feasible={int(step.trajectory_feasible)}"
            if np.isfinite(step.trajectory_clearance_m)
            else f"Traj: clear=n/a feasible={int(step.trajectory_feasible)}"
        ),
        f"Replanned: {step.replanned}",
        (
            "Perception: "
            f"raw={len(raw_detections)} "
            f"track={len(tracks)} "
            f"depth={len(visible_obstacles)} "
            f"plan={len(planning_obstacles)}"
        ),
        f"Dynamic: {sum(1 for obs in visible_obstacles if obs.get('dynamic', False))}",
        "Debug: Y=YOLO  C=Track  O=Depth  R/G/B=Planning",
        f"IR: {ir_distance_m:.2f} m" if ir_distance_m is not None else "IR: unavailable",
    ]


def run_robot(dry_run=False, max_steps_per_goal=None, use_perception=True, log_path=None, visualize=NAV_VIS_DEFAULT_ENABLED):
    session = RoboMasterSession(conn_type=CONN_TYPE)
    robot = RobotInterface(session.ep)
    camera = RoboMasterCamera(session.ep)
    navigator = NavigationStack(dt=CONTROL_DT)
    safety_supervisor = SafetySupervisor()
    state_estimator = RobotStateEstimator() if STATE_ESTIMATION_ENABLED else None
    if log_path is None:
        log_path = os.path.join(CURRENT_DIR, "logs", f"hardware_log_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    logger = RunLogger(log_path)
    print(f"[RUN] logging to {logger.csv_path}")
    camera_visualizer = CameraOverlayVisualizer(enabled=visualize) if visualize else None
    map_visualizer = (
        NavigationVisualizer.from_costmap_bounds(
            navigator.map_fusion.planning_costmap.bounds,
            enabled=visualize,
        )
        if visualize
        else None
    )
    path_history = []

    try:
        first_frame = camera.get_frame()
        perception = ObstaclePerception(frame_shape=first_frame.shape) if use_perception else None
        robot.reset_pose()
        raw_pose = robot.get_pose()
        if state_estimator is not None:
            state_estimator.reset(raw_pose)
        last_state_update_s = time.monotonic()

        if use_perception and STARTUP_PERCEPTION_SETTLE_S > 0.0:
            print(f"[RUN] warming up perception for {STARTUP_PERCEPTION_SETTLE_S:.1f}s")
            robot.stop()
            warmup_start = time.monotonic()
            warmup_goal = np.asarray(TARGETS[0], dtype=np.float64) if len(TARGETS) else np.asarray(raw_pose[:2], dtype=np.float64)
            warmup_count = 0
            max_warmup_s = max(float(STARTUP_PERCEPTION_MAX_SETTLE_S), float(STARTUP_PERCEPTION_SETTLE_S))
            while True:
                warmup_elapsed_s = time.monotonic() - warmup_start
                if warmup_elapsed_s >= STARTUP_PERCEPTION_SETTLE_S and warmup_count >= STARTUP_PERCEPTION_MIN_FRAMES:
                    break
                if warmup_elapsed_s >= max_warmup_s:
                    break
                t0 = time.time()
                raw_pose = robot.get_pose()
                now_mono = time.monotonic()
                state_dt = max(now_mono - last_state_update_s, CONTROL_DT)
                last_state_update_s = now_mono
                if state_estimator is not None:
                    state = state_estimator.update(
                        raw_pose=raw_pose,
                        dt=state_dt,
                        commanded_v=0.0,
                        commanded_w=0.0,
                    )
                    pose = state[:3]
                else:
                    state = np.array([raw_pose[0], raw_pose[1], raw_pose[2], 0.0, 0.0], dtype=np.float64)
                    pose = raw_pose

                frame = camera.get_frame()
                snapshot = perception.process_frame(
                    frame,
                    pose,
                    timestamp=t0,
                    robot_state=state,
                    robot_state_timestamp=t0,
                    return_debug=True,
                )
                scored_obstacles = _score_obstacles(snapshot.obstacles, pose, warmup_goal)
                obstacles = _planning_obstacles(scored_obstacles)
                raw_detections = snapshot.detections
                tracks = snapshot.tracks
                ir_distance_m = robot.get_ir_distance_m()

                keep_running = True
                status_lines = [
                    "Startup perception warmup",
                    f"Hold: {max(0.0, STARTUP_PERCEPTION_SETTLE_S - (time.monotonic() - warmup_start)):.1f}s",
                    f"Frames: {warmup_count}/{STARTUP_PERCEPTION_MIN_FRAMES}",
                    f"Perception: raw={len(raw_detections)} track={len(tracks)} depth={len(scored_obstacles)} plan={len(obstacles)}",
                    f"IR: {ir_distance_m:.2f} m" if ir_distance_m is not None else "IR: unavailable",
                ]
                if camera_visualizer is not None:
                    keep_running = camera_visualizer.show(
                        frame,
                        wait_ms=1,
                        pose=pose,
                        goal_xy=warmup_goal,
                        global_path=[],
                        local_path=[],
                        obstacles=obstacles,
                        raw_detections=raw_detections,
                        visible_obstacles=scored_obstacles,
                        camera_matrix=perception.scaled_camera_matrix,
                        tracks=tracks,
                        local_goal_xy=warmup_goal,
                        status_lines=status_lines,
                    )
                if keep_running and map_visualizer is not None:
                    keep_running = map_visualizer.show(
                        wait_ms=1,
                        pose=pose,
                        goal_xy=warmup_goal,
                        global_path=[],
                        local_path=[],
                        obstacles=scored_obstacles,
                        path_history=path_history,
                        costmap_grid=None,
                        local_goal_xy=warmup_goal,
                        status_lines=status_lines,
                        show_danger_zone=False,
                    )
                if not keep_running:
                    robot.stop()
                    return

                if logger is not None:
                    logger.write(
                        {
                            "t": round(t0, 3),
                            "goal_x": float(warmup_goal[0]),
                            "goal_y": float(warmup_goal[1]),
                            "pose_x": float(pose[0]),
                            "pose_y": float(pose[1]),
                            "pose_yaw": float(pose[2]),
                            "state_v": float(state[3]),
                            "state_w": float(state[4]),
                            "raw_pose_x": float(raw_pose[0]),
                            "raw_pose_y": float(raw_pose[1]),
                            "raw_pose_yaw": float(raw_pose[2]),
                            "risk": "WARMUP",
                            "planner_mode": "WARMUP",
                            "safety_state": "WARMUP",
                            "safety_override_active": 0,
                            "num_obstacles": len(obstacles),
                            "num_dynamic": sum(1 for obs in obstacles if obs.get("dynamic", False)),
                            "v_cmd": 0.0,
                            "w_cmd": 0.0,
                            "distance_to_goal": float(np.linalg.norm(warmup_goal - np.asarray(pose[:2], dtype=np.float64))),
                            "trajectory_feasible": 1,
                            "trajectory_clearance_m": "",
                            "final_goal_distance": float(np.linalg.norm(warmup_goal - np.asarray(pose[:2], dtype=np.float64))),
                            "ir_distance_m": "" if ir_distance_m is None else float(ir_distance_m),
                        }
                    )

                robot.stop()
                warmup_count += 1
                elapsed = time.time() - t0
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
            navigator.reset_guidance_state(reset_velocity=True)
            print(f"[RUN] perception warmup complete frames={warmup_count}")

        for goal in TARGETS:
            navigator.reset()
            safety_supervisor.reset()
            first_detected = None
            print(f"[RUN] moving to goal=({goal[0]:.2f}, {goal[1]:.2f})")
            step_count = 0

            while True:
                t0 = time.time()
                raw_pose = robot.get_pose()
                now_mono = time.monotonic()
                state_dt = max(now_mono - last_state_update_s, CONTROL_DT)
                last_state_update_s = now_mono

                if state_estimator is not None:
                    state = state_estimator.update(
                        raw_pose=raw_pose,
                        dt=state_dt,
                        commanded_v=robot.last_v,
                        commanded_w=robot.last_w,
                    )
                    pose = state[:3]
                else:
                    state = np.array(
                        [raw_pose[0], raw_pose[1], raw_pose[2], robot.last_v, robot.last_w],
                        dtype=np.float64,
                    )
                    pose = raw_pose

                final_goal_distance = float(
                    np.linalg.norm(np.asarray(goal, dtype=np.float64) - np.asarray(pose[:2], dtype=np.float64))
                )
                frame = camera.get_frame()
                if use_perception:
                    snapshot = perception.process_frame(
                        frame,
                        pose,
                        timestamp=t0,
                        robot_state=state,
                        robot_state_timestamp=t0,
                        return_debug=True,
                    )
                    scored_obstacles = _score_obstacles(snapshot.obstacles, pose, goal)
                    obstacles = _planning_obstacles(scored_obstacles)
                    raw_detections = snapshot.detections
                    tracks = snapshot.tracks
                    camera_matrix = perception.scaled_camera_matrix
                else:
                    raw_detections = []
                    scored_obstacles = []
                    obstacles = []
                    tracks = {}
                    camera_matrix = None

                nearest_obstacle = _nearest_perceived_obstacle(scored_obstacles)
                if first_detected is None and nearest_obstacle is not None:
                    first_detected = dict(nearest_obstacle)

                ir_distance_m = robot.get_ir_distance_m()
                emergency_obstacle = _perception_emergency_obstacle(scored_obstacles)
                step = navigator.step(
                    pose,
                    goal,
                    obstacles,
                )
                safety_decision = safety_supervisor.evaluate(
                    planned_v=step.v_cmd,
                    planned_w=step.w_cmd,
                    dt=state_dt,
                    state_v=float(state[3]),
                    ir_distance_m=ir_distance_m,
                    perception_emergency_obstacle=emergency_obstacle,
                    visible_obstacles=scored_obstacles,
                    trajectory_feasible=step.trajectory_feasible,
                    trajectory_clearance_m=step.trajectory_clearance_m,
                )
                v_cmd = safety_decision.v_cmd
                w_cmd = safety_decision.w_cmd
                status = safety_decision.status if safety_decision.override_active else step.risk_state
                frontal_guard_obstacle = (
                    safety_decision.source_obstacle
                    if safety_decision.state_name == "FRONTAL_GUARD"
                    else None
                )
                if safety_decision.reset_controller:
                    if safety_decision.state_name in {"STOP", "REVERSE", "RECHECK"}:
                        navigator.reset_guidance_state(reset_velocity=True)
                    else:
                        navigator.reset_tracking_controller()

                path_history.append((float(pose[0]), float(pose[1])))

                keep_running = True
                if camera_visualizer is not None:
                    keep_running = camera_visualizer.show(
                        frame,
                        wait_ms=1,
                        pose=pose,
                        goal_xy=goal,
                        global_path=step.global_path,
                        local_path=step.local_path,
                        obstacles=obstacles,
                        raw_detections=raw_detections,
                        visible_obstacles=scored_obstacles,
                        camera_matrix=camera_matrix,
                        tracks=tracks,
                        local_goal_xy=step.local_goal_xy,
                        status_lines=_visual_status_lines(
                            step,
                            status,
                            raw_detections,
                            tracks,
                            scored_obstacles,
                            obstacles,
                            ir_distance_m,
                            v_cmd,
                            w_cmd,
                        ),
                    )
                if keep_running and map_visualizer is not None:
                    keep_running = map_visualizer.show(
                        wait_ms=1,
                        pose=pose,
                        goal_xy=goal,
                        global_path=step.global_path,
                        local_path=step.local_path,
                        obstacles=scored_obstacles,
                        path_history=path_history,
                        costmap_grid=None,
                        local_goal_xy=step.local_goal_xy,
                        status_lines=_visual_status_lines(
                            step,
                            status,
                            raw_detections,
                            tracks,
                            scored_obstacles,
                            obstacles,
                            ir_distance_m,
                            v_cmd,
                            w_cmd,
                        ),
                        show_danger_zone=False,
                    )
                if not keep_running:
                    robot.stop()
                    return

                if dry_run:
                    robot.stop()
                else:
                    robot.send_control(v_cmd, w_cmd)

                print(
                    f"[RUN] pose=({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}) "
                    f"risk={status:<13} "
                    f"replan={step.replanned} "
                    f"obs={len(obstacles)}/{len(scored_obstacles)} "
                    f"v={v_cmd:.2f} "
                    f"w={w_cmd:.2f} "
                    f"d_goal={step.distance_to_goal:.2f}"
                )

                if logger is not None:
                    logger.write(
                        {
                            "t": round(t0, 3),
                            "goal_x": float(goal[0]),
                            "goal_y": float(goal[1]),
                            "pose_x": float(pose[0]),
                            "pose_y": float(pose[1]),
                            "pose_yaw": float(pose[2]),
                            "state_v": float(state[3]),
                            "state_w": float(state[4]),
                            "raw_pose_x": float(raw_pose[0]),
                            "raw_pose_y": float(raw_pose[1]),
                            "raw_pose_yaw": float(raw_pose[2]),
                            "risk": status,
                            "planner_mode": step.risk_state,
                            "safety_state": safety_decision.state_name,
                            "safety_override_active": int(safety_decision.override_active),
                            "num_obstacles": len(obstacles),
                            "num_dynamic": sum(1 for obs in obstacles if obs.get("dynamic", False)),
                            "v_cmd": float(v_cmd),
                            "w_cmd": float(w_cmd),
                            "distance_to_goal": float(step.distance_to_goal),
                            "trajectory_feasible": int(bool(step.trajectory_feasible)),
                            "trajectory_clearance_m": (
                                ""
                                if not np.isfinite(step.trajectory_clearance_m)
                                else float(step.trajectory_clearance_m)
                            ),
                            "final_goal_distance": final_goal_distance,
                            "nearest_class": "" if nearest_obstacle is None else str(nearest_obstacle.get("class_name", "")),
                            "nearest_depth_m": "" if nearest_obstacle is None else float(nearest_obstacle.get("depth_m", "")),
                            "nearest_x_robot": "" if nearest_obstacle is None else float(nearest_obstacle.get("x_robot", "")),
                            "nearest_y_robot": "" if nearest_obstacle is None else float(nearest_obstacle.get("y_robot", "")),
                            "nearest_distance_m": (
                                ""
                                if nearest_obstacle is None
                                else float(
                                    np.hypot(
                                        float(nearest_obstacle.get("x_robot", nearest_obstacle.get("depth_m", 999.0))),
                                        float(nearest_obstacle.get("y_robot", 0.0)),
                                    )
                                )
                            ),
                            "nearest_radius_m": "" if nearest_obstacle is None else float(nearest_obstacle.get("r", "")),
                            "nearest_risk_level": "" if nearest_obstacle is None else str(nearest_obstacle.get("risk_level", "")),
                            "nearest_risk_weight": "" if nearest_obstacle is None else float(nearest_obstacle.get("risk_weight", "")),
                            "nearest_closing_speed_mps": "" if nearest_obstacle is None else float(nearest_obstacle.get("closing_speed_mps", "")),
                            "nearest_path_intersects_robot": "" if nearest_obstacle is None else int(bool(nearest_obstacle.get("path_intersects_robot", False))),
                            "nearest_predicted_in_danger_zone": "" if nearest_obstacle is None else int(bool(nearest_obstacle.get("predicted_in_danger_zone", False))),
                            "frontal_guard_active": int(frontal_guard_obstacle is not None),
                            "frontal_guard_x_robot": "" if frontal_guard_obstacle is None else float(frontal_guard_obstacle.get("x_robot", "")),
                            "frontal_guard_y_robot": "" if frontal_guard_obstacle is None else float(frontal_guard_obstacle.get("y_robot", "")),
                            "frontal_guard_distance_m": (
                                ""
                                if frontal_guard_obstacle is None
                                else float(
                                    np.hypot(
                                        float(frontal_guard_obstacle.get("x_robot", frontal_guard_obstacle.get("depth_m", 999.0))),
                                        float(frontal_guard_obstacle.get("y_robot", 0.0)),
                                    )
                                )
                            ),
                            "ir_distance_m": "" if ir_distance_m is None else float(ir_distance_m),
                            "first_detected_class": "" if first_detected is None else str(first_detected.get("class_name", "")),
                            "first_detected_depth_m": "" if first_detected is None else float(first_detected.get("depth_m", "")),
                            "first_detected_x_robot": "" if first_detected is None else float(first_detected.get("x_robot", "")),
                            "first_detected_y_robot": "" if first_detected is None else float(first_detected.get("y_robot", "")),
                            "first_detected_distance_m": (
                                ""
                                if first_detected is None
                                else float(
                                    np.hypot(
                                        float(first_detected.get("x_robot", first_detected.get("depth_m", 999.0))),
                                        float(first_detected.get("y_robot", 0.0)),
                                    )
                                )
                            ),
                        }
                    )

                step_count += 1
                if final_goal_distance <= navigator.goal_tol:
                    robot.stop()
                    break
                if max_steps_per_goal is not None and step_count >= max_steps_per_goal:
                    robot.stop()
                    break

                elapsed = time.time() - t0
                if elapsed < CONTROL_DT:
                    time.sleep(CONTROL_DT - elapsed)
    finally:
        try:
            robot.stop()
        finally:
            if logger is not None:
                logger.close()
            camera.close()
            robot.close()
            session.close()
            if camera_visualizer is not None:
                camera_visualizer.close()
            if map_visualizer is not None:
                map_visualizer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Probe the live robot stack without sending motion commands.")
    parser.add_argument("--max-steps", type=int, default=None, help="Limit control cycles per goal.")
    parser.add_argument("--no-perception", action="store_true", help="Run the controller without obstacle perception.")
    parser.add_argument("--no-vis", action="store_true", help="Disable the camera-frame navigation overlay window.")
    parser.add_argument("--log-path", type=str, default=None, help="Optional CSV log output path.")
    args = parser.parse_args()
    run_robot(
        dry_run=args.dry_run,
        max_steps_per_goal=args.max_steps,
        use_perception=not args.no_perception,
        log_path=args.log_path,
        visualize=not args.no_vis,
    )


if __name__ == "__main__":
    main()
