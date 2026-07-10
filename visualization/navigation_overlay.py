import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from config import (
        CAMERA_FORWARD_OFFSET_M,
        CAMERA_HEIGHT_M,
        FOOTPRINT_VERTICES,
        NAV_VIS_COSTMAP_ALPHA,
        NAV_VIS_MARGIN_PX,
        NAV_VIS_PANEL_WIDTH_PX,
        NAV_VIS_PIXELS_PER_M,
        NAV_VIS_WINDOW_NAME,
        ROBOT_FOOTPRINT_RADIUS_M,
        WINDOW_NAME,
        DANGER_ZONE_FAR_HALF_WIDTH_M,
        DANGER_ZONE_FAR_X_M,
        DANGER_ZONE_NEAR_HALF_WIDTH_M,
        DANGER_ZONE_NEAR_X_M,
    )
    from perception.geometry import build_danger_zone_polygon, robot_to_world, world_to_pixel, world_to_robot
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        CAMERA_FORWARD_OFFSET_M,
        CAMERA_HEIGHT_M,
        FOOTPRINT_VERTICES,
        NAV_VIS_COSTMAP_ALPHA,
        NAV_VIS_MARGIN_PX,
        NAV_VIS_PANEL_WIDTH_PX,
        NAV_VIS_PIXELS_PER_M,
        NAV_VIS_WINDOW_NAME,
        ROBOT_FOOTPRINT_RADIUS_M,
        WINDOW_NAME,
        DANGER_ZONE_FAR_HALF_WIDTH_M,
        DANGER_ZONE_FAR_X_M,
        DANGER_ZONE_NEAR_HALF_WIDTH_M,
        DANGER_ZONE_NEAR_X_M,
    )
    from ..perception.geometry import build_danger_zone_polygon, robot_to_world, world_to_pixel, world_to_robot


Point2D = Tuple[float, float]
RAW_DETECTION_COLOR = (0, 235, 255)
TRACK_BOX_COLOR = (255, 255, 0)
DEPTH_VALID_COLOR = (0, 165, 255)


def _obstacle_display_color(obstacle: Optional[Dict[str, float]]):
    if obstacle is None:
        return (0, 255, 255)
    if bool(obstacle.get("dynamic", False)):
        return (255, 0, 0)
    if bool(obstacle.get("in_danger_zone", False)):
        return (0, 0, 255)
    return (0, 180, 0)


class NavigationVisualizer:
    def __init__(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        *,
        pixels_per_meter: int = NAV_VIS_PIXELS_PER_M,
        margin_px: int = NAV_VIS_MARGIN_PX,
        panel_width_px: int = NAV_VIS_PANEL_WIDTH_PX,
        window_name: str = NAV_VIS_WINDOW_NAME,
        enabled: bool = True,
    ):
        self.xmin = float(xmin)
        self.xmax = float(xmax)
        self.ymin = float(ymin)
        self.ymax = float(ymax)
        self.pixels_per_meter = int(max(40, pixels_per_meter))
        self.margin_px = int(max(12, margin_px))
        self.panel_width_px = int(max(180, panel_width_px))
        self.window_name = str(window_name)
        self.enabled = bool(enabled)
        self._available = bool(enabled)
        self._warned = False

        self.map_width_px = int(round((self.xmax - self.xmin) * self.pixels_per_meter))
        self.map_height_px = int(round((self.ymax - self.ymin) * self.pixels_per_meter))
        self.canvas_width = self.map_width_px + (2 * self.margin_px) + self.panel_width_px
        self.canvas_height = self.map_height_px + (2 * self.margin_px)
        self.map_left = self.margin_px
        self.map_top = self.margin_px
        self.map_right = self.map_left + self.map_width_px
        self.map_bottom = self.map_top + self.map_height_px

    @classmethod
    def from_costmap_bounds(cls, bounds, **kwargs) -> "NavigationVisualizer":
        return cls(bounds.xmin, bounds.xmax, bounds.ymin, bounds.ymax, **kwargs)

    def _world_to_canvas(self, point_xy: Sequence[float]) -> Tuple[int, int]:
        x = float(point_xy[0])
        y = float(point_xy[1])
        px = self.map_left + int(round((x - self.xmin) * self.pixels_per_meter))
        py = self.map_bottom - int(round((y - self.ymin) * self.pixels_per_meter))
        return px, py

    def _polyline_points(self, path: Iterable[Sequence[float]]) -> Optional[np.ndarray]:
        pts = []
        for point in path:
            arr = np.asarray(point, dtype=np.float64).reshape(-1)
            if arr.size < 2:
                continue
            pts.append(self._world_to_canvas(arr[:2]))
        if len(pts) < 2:
            return None
        return np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)

    def _draw_grid(self, canvas: np.ndarray) -> None:
        cv2.rectangle(
            canvas,
            (self.map_left, self.map_top),
            (self.map_right, self.map_bottom),
            (205, 205, 205),
            2,
        )

        x_tick = math.floor(self.xmin * 2.0) / 2.0
        while x_tick <= self.xmax + 1e-9:
            px, _ = self._world_to_canvas((x_tick, self.ymin))
            color = (228, 228, 228) if not math.isclose(x_tick % 1.0, 0.0, abs_tol=1e-6) else (214, 214, 214)
            cv2.line(canvas, (px, self.map_top), (px, self.map_bottom), color, 1)
            x_tick += 0.5

        y_tick = math.floor(self.ymin * 2.0) / 2.0
        while y_tick <= self.ymax + 1e-9:
            _, py = self._world_to_canvas((self.xmin, y_tick))
            color = (228, 228, 228) if not math.isclose(y_tick % 1.0, 0.0, abs_tol=1e-6) else (214, 214, 214)
            cv2.line(canvas, (self.map_left, py), (self.map_right, py), color, 1)
            y_tick += 0.5

    def _draw_costmap(self, canvas: np.ndarray, costmap_grid: Optional[np.ndarray]) -> None:
        if costmap_grid is None:
            return
        grid = np.asarray(costmap_grid, dtype=np.float32)
        if grid.ndim != 2 or grid.size == 0:
            return
        grid = np.clip(grid, 0.0, 1.0)
        if float(np.max(grid)) <= 1e-6:
            return

        overlay = np.zeros((grid.shape[0], grid.shape[1], 3), dtype=np.uint8)
        occ = np.asarray(np.round(grid * 255.0), dtype=np.uint8)
        overlay[..., 2] = occ
        overlay[..., 1] = np.asarray(np.round(occ * 0.55), dtype=np.uint8)
        overlay = np.flipud(overlay)
        overlay = cv2.resize(
            overlay,
            (self.map_width_px, self.map_height_px),
            interpolation=cv2.INTER_NEAREST,
        )

        roi = canvas[self.map_top:self.map_bottom, self.map_left:self.map_right]
        cv2.addWeighted(overlay, NAV_VIS_COSTMAP_ALPHA, roi, 1.0 - NAV_VIS_COSTMAP_ALPHA, 0.0, roi)

    def _draw_path(self, canvas: np.ndarray, path: Iterable[Sequence[float]], color, thickness: int) -> None:
        pts = self._polyline_points(path)
        if pts is None:
            return
        cv2.polylines(canvas, [pts], False, color, thickness, cv2.LINE_AA)

    def _danger_zone_world(self, pose: Sequence[float]) -> np.ndarray:
        robot_poly = np.array(
            [
                [DANGER_ZONE_NEAR_X_M, -DANGER_ZONE_NEAR_HALF_WIDTH_M],
                [DANGER_ZONE_FAR_X_M, -DANGER_ZONE_FAR_HALF_WIDTH_M],
                [DANGER_ZONE_FAR_X_M, DANGER_ZONE_FAR_HALF_WIDTH_M],
                [DANGER_ZONE_NEAR_X_M, DANGER_ZONE_NEAR_HALF_WIDTH_M],
            ],
            dtype=np.float64,
        )
        world_poly = []
        for x_robot, y_robot in robot_poly:
            world_poly.append(robot_to_world(float(x_robot), float(y_robot), pose))
        return np.asarray(world_poly, dtype=np.float64)

    def _draw_danger_zone(self, canvas: np.ndarray, pose: Sequence[float]) -> None:
        poly_world = self._danger_zone_world(pose)
        poly_px = np.asarray([self._world_to_canvas(point) for point in poly_world], dtype=np.int32).reshape(-1, 1, 2)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly_px], (180, 225, 255))
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0.0, canvas)
        cv2.polylines(canvas, [poly_px], True, (0, 180, 220), 2, cv2.LINE_AA)

    def _draw_goal(self, canvas: np.ndarray, goal_xy: Sequence[float]) -> None:
        gx, gy = self._world_to_canvas(goal_xy)
        cv2.circle(canvas, (gx, gy), 8, (50, 160, 60), 2, cv2.LINE_AA)
        cv2.line(canvas, (gx - 9, gy), (gx + 9, gy), (50, 160, 60), 2, cv2.LINE_AA)
        cv2.line(canvas, (gx, gy - 9), (gx, gy + 9), (50, 160, 60), 2, cv2.LINE_AA)

    def _draw_robot(self, canvas: np.ndarray, pose: Sequence[float]) -> None:
        robot_poly = []
        for x_robot, y_robot in FOOTPRINT_VERTICES:
            robot_poly.append(robot_to_world(float(x_robot), float(y_robot), pose))
        poly_px = np.asarray([self._world_to_canvas(point) for point in robot_poly], dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(canvas, [poly_px], (52, 52, 52))
        cv2.polylines(canvas, [poly_px], True, (18, 18, 18), 2, cv2.LINE_AA)

        start = self._world_to_canvas(pose[:2])
        end_world = robot_to_world(ROBOT_FOOTPRINT_RADIUS_M * 1.35, 0.0, pose)
        end = self._world_to_canvas(end_world)
        cv2.arrowedLine(canvas, start, end, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.28)

    def _draw_local_goal(self, canvas: np.ndarray, local_goal_xy: Optional[Sequence[float]]) -> None:
        if local_goal_xy is None:
            return
        lx, ly = self._world_to_canvas(local_goal_xy)
        cv2.circle(canvas, (lx, ly), 6, (112, 73, 219), -1, cv2.LINE_AA)
        cv2.circle(canvas, (lx, ly), 8, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_obstacle(self, canvas: np.ndarray, obstacle: Dict[str, float]) -> None:
        center = np.array([float(obstacle.get("x", 0.0)), float(obstacle.get("y", 0.0))], dtype=np.float64)
        cx, cy = self._world_to_canvas(center)
        is_dynamic = bool(obstacle.get("dynamic", False))
        main_color = _obstacle_display_color(obstacle)

        radius_px = max(4, int(round(float(obstacle.get("r", 0.10)) * self.pixels_per_meter)))
        inflated_px = max(radius_px + 1, int(round(float(obstacle.get("r_eff", obstacle.get("field_r", obstacle.get("r", 0.10)))) * self.pixels_per_meter)))
        influence_px = max(inflated_px + 1, int(round(float(obstacle.get("influence_r", obstacle.get("r_eff", obstacle.get("r", 0.10)))) * self.pixels_per_meter)))

        cv2.circle(canvas, (cx, cy), influence_px, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), inflated_px, main_color, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), radius_px, main_color, -1, cv2.LINE_AA)

        if is_dynamic and "pred_x" in obstacle and "pred_y" in obstacle:
            pred = self._world_to_canvas((float(obstacle["pred_x"]), float(obstacle["pred_y"])))
            if math.hypot(pred[0] - cx, pred[1] - cy) >= 6.0:
                cv2.arrowedLine(canvas, (cx, cy), pred, main_color, 2, cv2.LINE_AA, tipLength=0.22)
                cv2.circle(canvas, pred, 4, main_color, -1, cv2.LINE_AA)

        track_id = int(obstacle.get("track_id", -1))
        risk_level = str(obstacle.get("risk_level", "")).strip()
        label = f"{'D' if is_dynamic else 'S'}{track_id}"
        if risk_level:
            label += f" {risk_level}"
        cv2.putText(
            canvas,
            label,
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            main_color,
            1,
            cv2.LINE_AA,
        )

    def _draw_legend_line(self, canvas: np.ndarray, y: int, color, label: str, *, shape: str = "line") -> int:
        x0 = self.map_right + 22
        if shape == "line":
            cv2.line(canvas, (x0, y), (x0 + 32, y), color, 3, cv2.LINE_AA)
        elif shape == "zone":
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x0, y - 8), (x0 + 32, y + 8), (180, 225, 255), -1)
            cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0.0, canvas)
            cv2.rectangle(canvas, (x0, y - 8), (x0 + 32, y + 8), (0, 180, 220), 1)
        else:
            cv2.circle(canvas, (x0 + 16, y), 7, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (x0 + 44, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )
        return y + 24

    def _draw_status_panel(self, canvas: np.ndarray, status_lines: Sequence[str]) -> None:
        panel_left = self.map_right + 12
        cv2.rectangle(
            canvas,
            (panel_left, self.map_top),
            (self.canvas_width - self.margin_px, self.map_bottom),
            (245, 245, 245),
            -1,
        )

        title_x = panel_left + 14
        y = self.map_top + 28
        cv2.putText(
            canvas,
            "Navigation Overlay",
            (title_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (32, 32, 32),
            2,
            cv2.LINE_AA,
        )

        y += 26
        cv2.putText(
            canvas,
            "Legend",
            (title_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (72, 72, 72),
            1,
            cv2.LINE_AA,
        )

        y += 20
        y = self._draw_legend_line(canvas, y, (30, 30, 30), "Driven path")
        y = self._draw_legend_line(canvas, y, (255, 115, 35), "Global planned path")
        y = self._draw_legend_line(canvas, y, (95, 45, 220), "Local adjusted path")
        y = self._draw_legend_line(canvas, y, (255, 0, 0), "Dynamic obstacle", shape="circle")
        y = self._draw_legend_line(canvas, y, (0, 0, 255), "Obstacle in danger zone", shape="circle")
        y = self._draw_legend_line(canvas, y, (0, 180, 0), "Obstacle outside zone", shape="circle")
        y = self._draw_legend_line(canvas, y, (0, 180, 220), "Danger zone", shape="zone")

        y += 10
        cv2.putText(
            canvas,
            "Status",
            (title_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (72, 72, 72),
            1,
            cv2.LINE_AA,
        )

        y += 22
        for line in status_lines:
            cv2.putText(
                canvas,
                str(line),
                (title_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (55, 55, 55),
                1,
                cv2.LINE_AA,
            )
            y += 22

    def render(
        self,
        *,
        pose: Sequence[float],
        goal_xy: Sequence[float],
        global_path: Sequence[Sequence[float]],
        local_path: Sequence[Sequence[float]],
        obstacles: Sequence[Dict[str, float]],
        path_history: Optional[Sequence[Sequence[float]]] = None,
        costmap_grid: Optional[np.ndarray] = None,
        local_goal_xy: Optional[Sequence[float]] = None,
        status_lines: Optional[Sequence[str]] = None,
        show_danger_zone: bool = True,
    ) -> np.ndarray:
        canvas = np.full((self.canvas_height, self.canvas_width, 3), 252, dtype=np.uint8)
        self._draw_costmap(canvas, costmap_grid)
        self._draw_grid(canvas)
        if path_history:
            self._draw_path(canvas, path_history, (30, 30, 30), 2)
        if show_danger_zone:
            self._draw_danger_zone(canvas, pose)
        self._draw_path(canvas, global_path, (255, 115, 35), 2)
        self._draw_path(canvas, local_path, (95, 45, 220), 3)
        for obstacle in obstacles:
            self._draw_obstacle(canvas, obstacle)
        self._draw_goal(canvas, goal_xy)
        self._draw_local_goal(canvas, local_goal_xy)
        self._draw_robot(canvas, pose)
        self._draw_status_panel(canvas, status_lines or [])
        return canvas

    def show(self, wait_ms: int = 1, **render_kwargs) -> bool:
        if not self.enabled:
            return True

        frame = self.render(**render_kwargs)
        if not self._available:
            return True

        try:
            cv2.imshow(self.window_name, frame)
            key = cv2.waitKey(max(1, int(wait_ms))) & 0xFF
            return key != 27
        except cv2.error as exc:
            if not self._warned:
                print(f"[VIS] disabling overlay window: {exc}")
                self._warned = True
            self._available = False
            return True

    def close(self) -> None:
        if not self.enabled:
            return
        try:
            cv2.destroyWindow(self.window_name)
        except cv2.error:
            pass


class CameraOverlayVisualizer:
    def __init__(self, window_name: str = WINDOW_NAME, enabled: bool = True):
        self.window_name = str(window_name)
        self.enabled = bool(enabled)
        self._available = bool(enabled)
        self._warned = False

    @staticmethod
    def _as_point(point_xy: Sequence[float]) -> Optional[np.ndarray]:
        arr = np.asarray(point_xy, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            return None
        return arr[:2].copy()

    def _robot_to_pixel(
        self,
        x_robot: float,
        y_robot: float,
        camera_matrix: Optional[np.ndarray],
        frame_shape: Sequence[int],
    ) -> Optional[Tuple[int, int]]:
        if camera_matrix is None:
            return None

        z_cam = float(x_robot) - float(CAMERA_FORWARD_OFFSET_M)
        if z_cam <= 0.03:
            return None

        pixel = world_to_pixel(
            x=-float(y_robot),
            y=float(CAMERA_HEIGHT_M),
            z=z_cam,
            camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        )
        if pixel is None:
            return None

        h, w = int(frame_shape[0]), int(frame_shape[1])
        u, v = int(pixel[0]), int(pixel[1])
        if u < -40 or u >= (w + 40) or v < -40 or v >= (h + 40):
            return None
        return u, v

    def _world_to_pixel(
        self,
        point_xy: Sequence[float],
        pose: Sequence[float],
        camera_matrix: Optional[np.ndarray],
        frame_shape: Sequence[int],
    ) -> Optional[Tuple[int, int]]:
        pt = self._as_point(point_xy)
        if pt is None:
            return None
        x_robot, y_robot = world_to_robot(float(pt[0]), float(pt[1]), pose)
        return self._robot_to_pixel(x_robot, y_robot, camera_matrix, frame_shape)

    def _path_segments(
        self,
        path: Iterable[Sequence[float]],
        pose: Sequence[float],
        camera_matrix: Optional[np.ndarray],
        frame_shape: Sequence[int],
    ) -> Sequence[np.ndarray]:
        segments = []
        current = []
        for point in path:
            pixel = self._world_to_pixel(point, pose, camera_matrix, frame_shape)
            if pixel is None:
                if len(current) >= 2:
                    segments.append(np.asarray(current, dtype=np.int32).reshape(-1, 1, 2))
                current = []
                continue
            current.append(pixel)
        if len(current) >= 2:
            segments.append(np.asarray(current, dtype=np.int32).reshape(-1, 1, 2))
        return segments

    def _draw_path(
        self,
        frame: np.ndarray,
        path: Iterable[Sequence[float]],
        pose: Sequence[float],
        camera_matrix: Optional[np.ndarray],
        color,
        thickness: int,
    ) -> None:
        for seg in self._path_segments(path, pose, camera_matrix, frame.shape):
            cv2.polylines(frame, [seg], False, color, thickness, cv2.LINE_AA)

    def _danger_zone_polygon(
        self,
        camera_matrix: Optional[np.ndarray],
        frame_shape: Sequence[int],
    ) -> np.ndarray:
        robot_poly = [
            (DANGER_ZONE_NEAR_X_M, -DANGER_ZONE_NEAR_HALF_WIDTH_M),
            (DANGER_ZONE_FAR_X_M, -DANGER_ZONE_FAR_HALF_WIDTH_M),
            (DANGER_ZONE_FAR_X_M, DANGER_ZONE_FAR_HALF_WIDTH_M),
            (DANGER_ZONE_NEAR_X_M, DANGER_ZONE_NEAR_HALF_WIDTH_M),
        ]
        points = []
        for x_robot, y_robot in robot_poly:
            pixel = self._robot_to_pixel(x_robot, y_robot, camera_matrix, frame_shape)
            if pixel is not None:
                points.append(pixel)
        if len(points) < 3:
            h, w = int(frame_shape[0]), int(frame_shape[1])
            return build_danger_zone_polygon(w, h)
        return np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)

    def _obstacle_color(self, obstacle: Optional[Dict[str, float]]):
        return _obstacle_display_color(obstacle)

    @staticmethod
    def _bbox_tuple(bbox) -> Optional[Tuple[int, int, int, int]]:
        if bbox is None or len(bbox) != 4:
            return None
        x1, y1, x2, y2 = [int(v) for v in bbox]
        return x1, y1, x2, y2

    def _draw_bbox(
        self,
        frame: np.ndarray,
        bbox,
        color,
        thickness: int,
        *,
        label: Optional[str] = None,
        label_offset_y: int = 0,
    ) -> None:
        box = self._bbox_tuple(bbox)
        if box is None:
            return
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        if not label:
            return
        y_text = max(18, y1 - 8 - int(label_offset_y))
        cv2.putText(
            frame,
            str(label),
            (x1, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    def _draw_raw_detections(
        self,
        frame: np.ndarray,
        raw_detections: Optional[Sequence[Dict[str, object]]],
    ) -> None:
        for det in raw_detections or []:
            bbox = det.get("bbox")
            self._draw_bbox(frame, bbox, RAW_DETECTION_COLOR, 1)

    def _project_obstacle_radius_px(
        self,
        obstacle: Dict[str, float],
        camera_matrix: Optional[np.ndarray],
        frame_shape: Sequence[int],
        key: str = "r",
    ) -> Optional[int]:
        radius = float(obstacle.get(key, obstacle.get("r", 0.0)))
        if radius <= 1e-4:
            return None
        x_robot = float(obstacle.get("x_robot", obstacle.get("depth_m", 0.0)))
        y_robot = float(obstacle.get("y_robot", 0.0))
        center = self._robot_to_pixel(x_robot, y_robot, camera_matrix, frame_shape)
        side = self._robot_to_pixel(x_robot, y_robot + radius, camera_matrix, frame_shape)
        if center is None or side is None:
            return None
        return max(4, int(round(math.hypot(center[0] - side[0], center[1] - side[1]))))

    def _draw_obstacle_projection(
        self,
        frame: np.ndarray,
        obstacle: Dict[str, float],
        camera_matrix: Optional[np.ndarray],
    ) -> None:
        x_robot = float(obstacle.get("x_robot", obstacle.get("depth_m", 0.0)))
        y_robot = float(obstacle.get("y_robot", 0.0))
        center = self._robot_to_pixel(x_robot, y_robot, camera_matrix, frame.shape)
        if center is None:
            return

        color = self._obstacle_color(obstacle)
        body_px = self._project_obstacle_radius_px(obstacle, camera_matrix, frame.shape, key="r")
        if body_px is None:
            body_px = self._project_obstacle_radius_px(obstacle, camera_matrix, frame.shape, key="r_eff")
        if body_px is None:
            body_px = self._project_obstacle_radius_px(obstacle, camera_matrix, frame.shape, key="influence_r")

        if body_px is not None:
            cv2.circle(frame, center, body_px, color, 2, cv2.LINE_AA)
        cv2.circle(frame, center, 4, color, -1, cv2.LINE_AA)

        if bool(obstacle.get("dynamic", False)):
            pred_center = self._robot_to_pixel(
                float(obstacle.get("pred_x_robot", x_robot)),
                float(obstacle.get("pred_y_robot", y_robot)),
                camera_matrix,
                frame.shape,
            )
            if pred_center is not None and math.hypot(pred_center[0] - center[0], pred_center[1] - center[1]) >= 8.0:
                cv2.arrowedLine(frame, center, pred_center, color, 2, cv2.LINE_AA, tipLength=0.22)

    def _draw_perception_debug(
        self,
        frame: np.ndarray,
        raw_detections: Optional[Sequence[Dict[str, object]]],
        tracks: Optional[Dict[int, Dict[str, object]]],
        visible_obstacles: Sequence[Dict[str, float]],
        planning_obstacles: Sequence[Dict[str, float]],
        camera_matrix: Optional[np.ndarray],
    ) -> None:
        self._draw_raw_detections(frame, raw_detections)

        visible_by_id = {int(obs.get("track_id", -1)): obs for obs in visible_obstacles}
        planning_by_id = {int(obs.get("track_id", -1)): obs for obs in planning_obstacles}
        drawn_ids = set()

        for track_id, track in (tracks or {}).items():
            bbox = track.get("display_bbox", track.get("bbox"))
            self._draw_bbox(frame, bbox, TRACK_BOX_COLOR, 1, label=f"T{int(track_id)}")

            visible_obs = visible_by_id.get(int(track_id))
            if visible_obs is not None:
                self._draw_bbox(frame, bbox, DEPTH_VALID_COLOR, 2)

            plan_obs = planning_by_id.get(int(track_id))
            if plan_obs is not None:
                color = self._obstacle_color(plan_obs)
                class_name = str(track.get("class_name", "obj"))
                risk_level = str(plan_obs.get("risk_level", "")).strip()
                label = f"{'D' if plan_obs.get('dynamic', False) else 'S'}{int(track_id)}"
                if class_name:
                    label += f" {class_name}"
                if risk_level:
                    label += f" {risk_level}"
                self._draw_bbox(frame, bbox, color, 2, label=label, label_offset_y=16)
                self._draw_obstacle_projection(frame, plan_obs, camera_matrix)
                drawn_ids.add(int(track_id))

        for obs in planning_obstacles:
            if int(obs.get("track_id", -1)) in drawn_ids:
                continue
            self._draw_obstacle_projection(frame, obs, camera_matrix)

    def _draw_status(
        self,
        frame: np.ndarray,
        status_lines: Sequence[str],
    ) -> None:
        if not status_lines:
            return
        max_width = 0
        line_height = 22
        padding = 10
        for line in status_lines:
            (w, _), _ = cv2.getTextSize(str(line), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            max_width = max(max_width, w)
        box_w = max_width + 2 * padding
        box_h = len(status_lines) * line_height + 2 * padding

        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (12 + box_w, 12 + box_h), (24, 24, 24), -1)
        cv2.addWeighted(overlay, 0.48, frame, 0.52, 0.0, frame)

        y = 12 + padding + 15
        for line in status_lines:
            cv2.putText(
                frame,
                str(line),
                (22, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            y += line_height

    def render(
        self,
        frame: np.ndarray,
        *,
        pose: Sequence[float],
        goal_xy: Sequence[float],
        global_path: Sequence[Sequence[float]],
        local_path: Sequence[Sequence[float]],
        obstacles: Sequence[Dict[str, float]],
        camera_matrix: Optional[np.ndarray],
        raw_detections: Optional[Sequence[Dict[str, object]]] = None,
        visible_obstacles: Optional[Sequence[Dict[str, float]]] = None,
        tracks: Optional[Dict[int, Dict[str, object]]] = None,
        local_goal_xy: Optional[Sequence[float]] = None,
        status_lines: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        vis = np.asarray(frame).copy()

        zone_poly = self._danger_zone_polygon(camera_matrix, vis.shape)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [zone_poly], (180, 225, 255))
        cv2.addWeighted(overlay, 0.18, vis, 0.82, 0.0, vis)
        cv2.polylines(vis, [zone_poly], True, (0, 180, 220), 2, cv2.LINE_AA)

        self._draw_perception_debug(
            vis,
            raw_detections,
            tracks,
            visible_obstacles or [],
            obstacles,
            camera_matrix,
        )

        self._draw_status(vis, status_lines or [])
        return vis

    def show(self, frame: np.ndarray, wait_ms: int = 1, **render_kwargs) -> bool:
        if not self.enabled:
            return True

        vis = self.render(frame, **render_kwargs)
        if not self._available:
            return True

        try:
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(max(1, int(wait_ms))) & 0xFF
            return key != 27
        except cv2.error as exc:
            if not self._warned:
                print(f"[VIS] disabling camera overlay window: {exc}")
                self._warned = True
            self._available = False
            return True

    def close(self) -> None:
        if not self.enabled:
            return
        try:
            cv2.destroyWindow(self.window_name)
        except cv2.error:
            pass
