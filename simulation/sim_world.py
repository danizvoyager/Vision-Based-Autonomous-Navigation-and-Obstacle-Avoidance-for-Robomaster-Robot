from dataclasses import dataclass
import math
from typing import Dict, List

import numpy as np

try:
    from config import CONTROL_DT, GOAL_TOL
except ImportError:  # pragma: no cover - package fallback
    from ..config import CONTROL_DT, GOAL_TOL


@dataclass
class SimulationResult:
    reached_goal: bool
    steps: int
    final_pose: np.ndarray
    path_length_m: float
    min_clearance_m: float
    command_history: List[Dict[str, float]]


class SimulationWorld:
    def __init__(self, dt: float = CONTROL_DT):
        self.dt = float(dt)
        self.reset()

    def reset(self):
        self.pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.goal = np.array([2.4, 0.9], dtype=np.float64)
        self.obstacles: List[Dict[str, float]] = [
            {"x": 0.85, "y": 0.15, "vx": 0.0, "vy": 0.0, "r": 0.18, "dynamic": False},
            {"x": 1.55, "y": 0.55, "vx": 0.0, "vy": 0.0, "r": 0.20, "dynamic": False},
            {"x": 1.25, "y": -0.25, "vx": 0.0, "vy": 0.18, "r": 0.14, "dynamic": True},
            {"x": 2.00, "y": 0.90, "vx": 0.0, "vy": -0.14, "r": 0.14, "dynamic": True},
        ]
        self.bounds = (-0.8, 3.2, -1.6, 1.6)
        self.command_history: List[Dict[str, float]] = []
        self.path_history: List[np.ndarray] = [self.pose.copy()]

    def _wrap(self, angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _step_robot(self, v_cmd: float, w_cmd: float):
        x, y, yaw = self.pose
        x += v_cmd * math.cos(yaw) * self.dt
        y += v_cmd * math.sin(yaw) * self.dt
        yaw = self._wrap(yaw + w_cmd * self.dt)
        self.pose = np.array([x, y, yaw], dtype=np.float64)
        self.path_history.append(self.pose.copy())
        self.command_history.append({"v_cmd": float(v_cmd), "w_cmd": float(w_cmd)})

    def _step_obstacles(self):
        xmin, xmax, ymin, ymax = self.bounds
        for obs in self.obstacles:
            obs["x"] = float(obs["x"] + obs.get("vx", 0.0) * self.dt)
            obs["y"] = float(obs["y"] + obs.get("vy", 0.0) * self.dt)

            if obs["dynamic"]:
                if obs["x"] <= xmin or obs["x"] >= xmax:
                    obs["vx"] = float(-obs.get("vx", 0.0))
                    obs["x"] = float(np.clip(obs["x"], xmin, xmax))
                if obs["y"] <= ymin or obs["y"] >= ymax:
                    obs["vy"] = float(-obs.get("vy", 0.0))
                    obs["y"] = float(np.clip(obs["y"], ymin, ymax))

    def step(self, v_cmd: float, w_cmd: float):
        self._step_obstacles()
        self._step_robot(v_cmd, w_cmd)

    def obstacle_snapshot(self) -> List[Dict[str, float]]:
        return [dict(obs) for obs in self.obstacles]

    def distance_to_goal(self) -> float:
        return float(np.linalg.norm(self.goal - self.pose[:2]))

    def min_clearance(self) -> float:
        if not self.obstacles:
            return float("inf")

        p = self.pose[:2]
        best = float("inf")
        for obs in self.obstacles:
            c = np.array([obs["x"], obs["y"]], dtype=np.float64)
            d = np.linalg.norm(p - c) - obs["r"]
            best = min(best, float(d))
        return best

    def build_result(self, step_count: int) -> SimulationResult:
        path_length = 0.0
        for idx in range(1, len(self.path_history)):
            path_length += float(
                np.linalg.norm(self.path_history[idx][:2] - self.path_history[idx - 1][:2])
            )

        return SimulationResult(
            reached_goal=self.distance_to_goal() <= GOAL_TOL,
            steps=step_count,
            final_pose=self.pose.copy(),
            path_length_m=path_length,
            min_clearance_m=self.min_clearance(),
            command_history=list(self.command_history),
        )
