import math
import numpy as np

try:
    from config import (
        DANGER_ZONE_BOTTOM_WIDTH_FRAC,
        DANGER_ZONE_TOP_WIDTH_FRAC,
        DANGER_ZONE_TOP_Y_FRAC,
        DANGER_ZONE_BOTTOM_Y_FRAC,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        DANGER_ZONE_BOTTOM_WIDTH_FRAC,
        DANGER_ZONE_TOP_WIDTH_FRAC,
        DANGER_ZONE_TOP_Y_FRAC,
        DANGER_ZONE_BOTTOM_Y_FRAC,
    )


def scale_camera_matrix(camera_matrix, orig_size, target_size):
    orig_w, orig_h = orig_size
    target_w, target_h = target_size

    m = camera_matrix.copy().astype(np.float32)
    sx = target_w / orig_w
    sy = target_h / orig_h

    m[0, 0] *= sx
    m[1, 1] *= sy
    m[0, 2] *= sx
    m[1, 2] *= sy
    return m


def infer_camera_model_size(camera_matrix):
    """
    Infer the image size used during calibration from the principal point.

    For typical pinhole intrinsics, cx and cy lie near the image center.
    This gives us a practical fallback when the calibration file does not
    store the original image dimensions explicitly.
    """
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    width = max(1, int(round(2.0 * cx)))
    height = max(1, int(round(2.0 * cy)))
    return width, height


def pixel_depth_to_robot_xy(u, depth, camera_matrix):
    """
    Convert image horizontal location + metric depth into robot-frame ground-plane coordinates.

    Assumptions:
    - camera optical axis points approximately forward
    - depth is forward range
    - robot frame uses:
        x = forward
        y = left
    """
    fx = camera_matrix[0, 0]
    cx = camera_matrix[0, 2]

    x_cam = (u - cx) * depth / fx  # camera left/right
    x_robot = depth                # forward
    y_robot = -x_cam               # left positive

    return float(x_robot), float(y_robot)

# if camera is not calibrated use this function
# def pixel_depth_to_robot_xy(u, depth, camera_matrix, frame_width):
#     fx = float(camera_matrix[0, 0])
#     cx = float(frame_width * 0.5) if frame_width is not None else float(camera_matrix[0, 2])
#
#     x_cam = (u - cx) * depth / max(fx, 1e-6)
#     x_robot = depth
#     y_robot = -x_cam   # left positive
#
#     return float(x_robot), float(y_robot)


def robot_to_world(x_robot, y_robot, robot_pose):
    """
    Convert robot-frame 2D point into world-frame 2D point.
    robot_pose = (px, py, yaw)
    """
    px, py, yaw = robot_pose
    c = math.cos(yaw)
    s = math.sin(yaw)

    x_world = px + c * x_robot - s * y_robot
    y_world = py + s * x_robot + c * y_robot
    return float(x_world), float(y_world)


def world_to_robot(x_world, y_world, robot_pose):
    """
    Convert world-frame 2D point into robot-frame 2D point.
    robot_pose = (px, py, yaw)
    """
    px, py, yaw = robot_pose
    dx = float(x_world) - float(px)
    dy = float(y_world) - float(py)
    c = math.cos(yaw)
    s = math.sin(yaw)

    x_robot = c * dx + s * dy
    y_robot = -s * dx + c * dy
    return float(x_robot), float(y_robot)


def world_to_pixel(x, y, z, camera_matrix):
    if z <= 1e-6:
        return None
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    u = int(fx * x / z + cx)
    v = int(fy * y / z + cy)
    return u, v


def build_danger_zone_polygon(frame_w, frame_h):
    bottom_y = int(frame_h * DANGER_ZONE_BOTTOM_Y_FRAC)
    top_y = int(frame_h * DANGER_ZONE_TOP_Y_FRAC)

    bottom_half = int(frame_w * DANGER_ZONE_BOTTOM_WIDTH_FRAC * 0.5)
    top_half = int(frame_w * DANGER_ZONE_TOP_WIDTH_FRAC * 0.5)
    cx = frame_w // 2

    poly = np.array(
        [
            [cx - bottom_half, bottom_y],
            [cx + bottom_half, bottom_y],
            [cx + top_half, top_y],
            [cx - top_half, top_y],
        ],
        dtype=np.int32,
    )
    return poly
