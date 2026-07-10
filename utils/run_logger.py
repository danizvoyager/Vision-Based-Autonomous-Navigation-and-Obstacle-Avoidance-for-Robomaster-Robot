import csv
from pathlib import Path


class RunLogger:
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file,
            fieldnames=[
                "t",
                "goal_x",
                "goal_y",
                "pose_x",
                "pose_y",
                "pose_yaw",
                "state_v",
                "state_w",
                "raw_pose_x",
                "raw_pose_y",
                "raw_pose_yaw",
                "risk",
                "planner_mode",
                "safety_state",
                "safety_override_active",
                "num_obstacles",
                "num_dynamic",
                "v_cmd",
                "w_cmd",
                "distance_to_goal",
                "trajectory_feasible",
                "trajectory_clearance_m",
                "final_goal_distance",
                "nearest_class",
                "nearest_depth_m",
                "nearest_x_robot",
                "nearest_y_robot",
                "nearest_distance_m",
                "nearest_radius_m",
                "nearest_risk_level",
                "nearest_risk_weight",
                "nearest_closing_speed_mps",
                "nearest_path_intersects_robot",
                "nearest_predicted_in_danger_zone",
                "frontal_guard_active",
                "frontal_guard_x_robot",
                "frontal_guard_y_robot",
                "frontal_guard_distance_m",
                "ir_distance_m",
                "first_detected_class",
                "first_detected_depth_m",
                "first_detected_x_robot",
                "first_detected_y_robot",
                "first_detected_distance_m",
            ],
            extrasaction="ignore",
        )
        self._writer.writeheader()

    def write(self, row):
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        try:
            self._file.close()
        except Exception:
            pass
