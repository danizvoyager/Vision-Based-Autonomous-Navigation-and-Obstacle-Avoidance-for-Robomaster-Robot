from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from config import (
        FRONTAL_GUARD_AHEAD_M,
        FRONTAL_GUARD_CENTER_EPS_M,
        FRONTAL_GUARD_CRAWL_SPEED_MPS,
        FRONTAL_GUARD_ENABLE,
        FRONTAL_GUARD_HALF_WIDTH_M,
        FRONTAL_GUARD_IR_CONFIRM_M,
        FRONTAL_GUARD_MAX_TURN_W,
        FRONTAL_GUARD_MIN_TURN_W,
        FRONTAL_GUARD_USE_IR,
        IR_SUPERVISOR_TRIGGER_DIST_M,
        IR_EMERGENCY_STOP_DIST_M,
        IR_ENABLE,
        IR_RECOVERY_REVERSE_V,
        MAX_V_CMD,
        MAX_W_CMD,
        PERCEPTION_EMERGENCY_REVERSE_MPS,
        SAFETY_SUPERVISOR_COLLISION_CRAWL_CLEARANCE_M,
        SAFETY_SUPERVISOR_COLLISION_CRAWL_SPEED_MPS,
        SAFETY_SUPERVISOR_COLLISION_STOP_CLEARANCE_M,
        SAFETY_SUPERVISOR_ENABLE,
        SAFETY_SUPERVISOR_IR_REVERSE_DISTANCE_M,
        SAFETY_SUPERVISOR_PERCEPTION_REVERSE_DISTANCE_M,
        SAFETY_SUPERVISOR_RECHECK_HOLD_S,
        SAFETY_SUPERVISOR_STOP_HOLD_S,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        FRONTAL_GUARD_AHEAD_M,
        FRONTAL_GUARD_CENTER_EPS_M,
        FRONTAL_GUARD_CRAWL_SPEED_MPS,
        FRONTAL_GUARD_ENABLE,
        FRONTAL_GUARD_HALF_WIDTH_M,
        FRONTAL_GUARD_IR_CONFIRM_M,
        FRONTAL_GUARD_MAX_TURN_W,
        FRONTAL_GUARD_MIN_TURN_W,
        FRONTAL_GUARD_USE_IR,
        IR_SUPERVISOR_TRIGGER_DIST_M,
        IR_EMERGENCY_STOP_DIST_M,
        IR_ENABLE,
        IR_RECOVERY_REVERSE_V,
        MAX_V_CMD,
        MAX_W_CMD,
        PERCEPTION_EMERGENCY_REVERSE_MPS,
        SAFETY_SUPERVISOR_COLLISION_CRAWL_CLEARANCE_M,
        SAFETY_SUPERVISOR_COLLISION_CRAWL_SPEED_MPS,
        SAFETY_SUPERVISOR_COLLISION_STOP_CLEARANCE_M,
        SAFETY_SUPERVISOR_ENABLE,
        SAFETY_SUPERVISOR_IR_REVERSE_DISTANCE_M,
        SAFETY_SUPERVISOR_PERCEPTION_REVERSE_DISTANCE_M,
        SAFETY_SUPERVISOR_RECHECK_HOLD_S,
        SAFETY_SUPERVISOR_STOP_HOLD_S,
    )


@dataclass
class SafetyDecision:
    v_cmd: float
    w_cmd: float
    status: str
    override_active: bool
    reset_controller: bool
    state_name: str
    source_obstacle: object = None


class SafetySupervisor:
    """
    Final-command safety gate below planning/control.
    """

    def __init__(self):
        self.enabled = bool(SAFETY_SUPERVISOR_ENABLE)
        self.stop_hold_s = float(max(SAFETY_SUPERVISOR_STOP_HOLD_S, 0.0))
        self.recheck_hold_s = float(max(SAFETY_SUPERVISOR_RECHECK_HOLD_S, 0.0))
        self.ir_reverse_distance_m = float(max(SAFETY_SUPERVISOR_IR_REVERSE_DISTANCE_M, 0.0))
        self.perception_reverse_distance_m = float(
            max(SAFETY_SUPERVISOR_PERCEPTION_REVERSE_DISTANCE_M, 0.0)
        )
        self.collision_stop_clearance_m = float(
            max(SAFETY_SUPERVISOR_COLLISION_STOP_CLEARANCE_M, 0.0)
        )
        self.collision_crawl_clearance_m = float(
            max(
                SAFETY_SUPERVISOR_COLLISION_CRAWL_CLEARANCE_M,
                self.collision_stop_clearance_m,
            )
        )
        self.collision_crawl_speed_mps = float(
            np.clip(SAFETY_SUPERVISOR_COLLISION_CRAWL_SPEED_MPS, 0.0, MAX_V_CMD)
        )
        self.reset()

    def reset(self):
        self._mode = "CLEAR"
        self._source = ""
        self._phase_timer_s = 0.0
        self._reverse_remaining_m = 0.0
        self._reverse_speed_mps = 0.0
        self._source_obstacle = None

    def _clip_command(self, v_cmd: float, w_cmd: float):
        return (
            float(np.clip(v_cmd, -MAX_V_CMD, MAX_V_CMD)),
            float(np.clip(w_cmd, -MAX_W_CMD, MAX_W_CMD)),
        )

    def _ir_triggered(self, ir_distance_m: Optional[float]) -> bool:
        trigger_dist_m = max(float(IR_SUPERVISOR_TRIGGER_DIST_M), float(IR_EMERGENCY_STOP_DIST_M))
        return bool(IR_ENABLE and ir_distance_m is not None and ir_distance_m <= trigger_dist_m)

    def _perception_triggered(self, perception_emergency_obstacle, ir_distance_m: Optional[float]) -> bool:
        if perception_emergency_obstacle is None:
            return False
        if (
            IR_ENABLE
            and FRONTAL_GUARD_USE_IR
            and ir_distance_m is not None
            and ir_distance_m > FRONTAL_GUARD_IR_CONFIRM_M
        ):
            return False
        return True

    def _start_emergency_sequence(self, source: str, source_obstacle=None):
        self._mode = "STOP"
        self._source = source
        self._source_obstacle = source_obstacle
        self._phase_timer_s = self.stop_hold_s
        if source == "IR":
            self._reverse_remaining_m = self.ir_reverse_distance_m
            self._reverse_speed_mps = -abs(float(IR_RECOVERY_REVERSE_V))
        else:
            self._reverse_remaining_m = self.perception_reverse_distance_m
            self._reverse_speed_mps = -abs(float(PERCEPTION_EMERGENCY_REVERSE_MPS))

    def _frontal_guard_obstacle(self, obstacles, ir_distance_m=None):
        if not FRONTAL_GUARD_ENABLE:
            return None

        candidates = [
            obs
            for obs in obstacles
            if 0.0 <= float(obs.get("x_robot", obs.get("depth_m", 999.0))) <= FRONTAL_GUARD_AHEAD_M
            and abs(float(obs.get("y_robot", 999.0))) <= FRONTAL_GUARD_HALF_WIDTH_M
        ]
        if not candidates:
            return None

        nearest = min(candidates, key=lambda obs: float(obs.get("x_robot", obs.get("depth_m", 999.0))))
        if FRONTAL_GUARD_USE_IR and ir_distance_m is not None and ir_distance_m > FRONTAL_GUARD_IR_CONFIRM_M:
            return None
        return nearest

    def _apply_frontal_guard(self, v_cmd, w_cmd, obstacle):
        x_robot = float(obstacle.get("x_robot", obstacle.get("depth_m", 999.0)))
        y_robot = float(obstacle.get("y_robot", 0.0))
        closeness = np.clip(1.0 - (x_robot / max(FRONTAL_GUARD_AHEAD_M, 1e-6)), 0.0, 1.0)
        turn_mag = FRONTAL_GUARD_MIN_TURN_W + closeness * (FRONTAL_GUARD_MAX_TURN_W - FRONTAL_GUARD_MIN_TURN_W)

        if y_robot > FRONTAL_GUARD_CENTER_EPS_M:
            turn_sign = -1.0
        elif y_robot < -FRONTAL_GUARD_CENTER_EPS_M:
            turn_sign = 1.0
        else:
            turn_sign = -1.0 if w_cmd > 0.0 else 1.0

        guarded_v = min(float(v_cmd), FRONTAL_GUARD_CRAWL_SPEED_MPS)
        guarded_w = turn_sign * max(abs(float(w_cmd)), turn_mag)
        return self._clip_command(guarded_v, guarded_w)

    def evaluate(
        self,
        planned_v: float,
        planned_w: float,
        dt: float,
        state_v: float = 0.0,
        ir_distance_m: Optional[float] = None,
        perception_emergency_obstacle=None,
        visible_obstacles=None,
        trajectory_feasible: bool = True,
        trajectory_clearance_m: float = float("inf"),
    ) -> SafetyDecision:
        visible_obstacles = [] if visible_obstacles is None else visible_obstacles
        planned_v, planned_w = self._clip_command(planned_v, planned_w)

        if not self.enabled:
            return SafetyDecision(planned_v, planned_w, "CLEAR", False, False, self._mode)

        dt = max(float(dt), 1e-3)
        ir_triggered = self._ir_triggered(ir_distance_m)
        perception_triggered = self._perception_triggered(perception_emergency_obstacle, ir_distance_m)

        if self._mode == "CLEAR":
            if ir_triggered:
                self._start_emergency_sequence("IR")
            elif perception_triggered:
                self._start_emergency_sequence("PERCEPTION", perception_emergency_obstacle)

        if self._mode == "STOP":
            self._phase_timer_s -= dt
            if self._phase_timer_s <= 0.0:
                if self._reverse_remaining_m > 1e-3:
                    self._mode = "REVERSE"
                else:
                    self._mode = "RECHECK"
                    self._phase_timer_s = self.recheck_hold_s
            return SafetyDecision(0.0, 0.0, f"{self._source}_STOP", True, True, self._mode, self._source_obstacle)

        if self._mode == "REVERSE":
            reverse_progress_m = max(abs(min(float(state_v), 0.0)), abs(self._reverse_speed_mps)) * dt
            self._reverse_remaining_m = max(0.0, self._reverse_remaining_m - reverse_progress_m)
            if self._reverse_remaining_m <= 1e-3:
                self._mode = "RECHECK"
                self._phase_timer_s = self.recheck_hold_s
            reverse_v, reverse_w = self._clip_command(self._reverse_speed_mps, 0.0)
            return SafetyDecision(reverse_v, reverse_w, f"{self._source}_REVERSE", True, True, self._mode, self._source_obstacle)

        if self._mode == "RECHECK":
            self._phase_timer_s -= dt
            if self._phase_timer_s <= 0.0:
                if ir_triggered:
                    self._start_emergency_sequence("IR")
                elif perception_triggered:
                    self._start_emergency_sequence("PERCEPTION", perception_emergency_obstacle)
                else:
                    self.reset()
            return SafetyDecision(
                0.0,
                0.0,
                f"{self._source}_RECHECK" if self._source else "RECHECK",
                True,
                True,
                self._mode,
                self._source_obstacle,
            )

        clearance_m = float(trajectory_clearance_m)
        finite_clearance = np.isfinite(clearance_m)
        if (not trajectory_feasible) or (
            finite_clearance and clearance_m <= self.collision_crawl_clearance_m
        ):
            crawl_v, crawl_w = self._clip_command(min(planned_v, self.collision_crawl_speed_mps), planned_w)
            return SafetyDecision(
                crawl_v,
                crawl_w,
                "COLLISION_CRAWL",
                bool(crawl_v != planned_v or crawl_w != planned_w),
                True,
                "COLLISION_CRAWL",
            )

        frontal_guard_obstacle = self._frontal_guard_obstacle(visible_obstacles, ir_distance_m=ir_distance_m)
        if frontal_guard_obstacle is not None:
            guarded_v, guarded_w = self._apply_frontal_guard(planned_v, planned_w, frontal_guard_obstacle)
            return SafetyDecision(
                guarded_v,
                guarded_w,
                "FRONTAL_GUARD",
                True,
                True,
                "FRONTAL_GUARD",
                frontal_guard_obstacle,
            )

        return SafetyDecision(planned_v, planned_w, "CLEAR", False, False, "CLEAR")
