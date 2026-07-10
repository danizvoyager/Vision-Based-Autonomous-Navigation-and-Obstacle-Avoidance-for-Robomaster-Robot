import numpy as np

try:
    from config import POSE_FUSION_ALPHA
except ImportError:  # pragma: no cover - package fallback
    from ..config import POSE_FUSION_ALPHA


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class PoseFusion:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

    def update(self, vo_dx, vo_dy, vo_dtheta, vo_conf, v_cmd, w_cmd, dt):
        # robot-motion prediction
        dx_pred = v_cmd * np.cos(self.theta) * dt
        dy_pred = v_cmd * np.sin(self.theta) * dt
        dtheta_pred = w_cmd * dt

        # monocular scale tied to commanded motion magnitude
        scale = max(abs(v_cmd) * dt, 1e-3)
        dx_cam_body = vo_dx * scale
        dy_cam_body = vo_dy * scale

        # rotate body-frame camera correction into world frame
        dx_cam = np.cos(self.theta) * dx_cam_body - np.sin(self.theta) * dy_cam_body
        dy_cam = np.sin(self.theta) * dx_cam_body + np.cos(self.theta) * dy_cam_body

        alpha = POSE_FUSION_ALPHA + 0.15 * (1.0 - vo_conf)
        alpha = float(np.clip(alpha, 0.55, 0.95))

        dx = alpha * dx_pred + (1.0 - alpha) * dx_cam
        dy = alpha * dy_pred + (1.0 - alpha) * dy_cam
        dtheta = alpha * dtheta_pred + (1.0 - alpha) * vo_dtheta

        self.x += dx
        self.y += dy
        self.theta = wrap_angle(self.theta + dtheta)
        return self.pose()

    def pose(self):
        return np.array([self.x, self.y, self.theta], dtype=np.float64)
