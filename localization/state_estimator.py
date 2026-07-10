import numpy as np

try:
    from config import (
        STATE_ESTIMATION_POSE_BLEND,
        STATE_ESTIMATION_USE_POSE_FUSION,
        STATE_ESTIMATION_VEL_ALPHA,
    )
    from .pose_fusion import PoseFusion
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        STATE_ESTIMATION_POSE_BLEND,
        STATE_ESTIMATION_USE_POSE_FUSION,
        STATE_ESTIMATION_VEL_ALPHA,
    )
    from .pose_fusion import PoseFusion


def wrap_angle(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def blend_angle(a, b, b_weight):
    a_weight = 1.0 - float(b_weight)
    s = a_weight * np.sin(a) + float(b_weight) * np.sin(b)
    c = a_weight * np.cos(a) + float(b_weight) * np.cos(b)
    return float(np.arctan2(s, c))


class RobotStateEstimator:
    """
    Lightweight state estimator for the live EP loop.

    It preserves the trusted chassis pose measurements while adding:
    - filtered pose prediction between telemetry updates
    - filtered linear/angular velocity estimates
    - an optional hook for future pose fusion inputs
    """

    def __init__(self, pose_blend=None, vel_alpha=None, use_pose_fusion=None):
        self.pose_blend = float(
            STATE_ESTIMATION_POSE_BLEND if pose_blend is None else pose_blend
        )
        self.vel_alpha = float(
            STATE_ESTIMATION_VEL_ALPHA if vel_alpha is None else vel_alpha
        )
        self.use_pose_fusion = bool(
            STATE_ESTIMATION_USE_POSE_FUSION
            if use_pose_fusion is None
            else use_pose_fusion
        )
        self._pose_fusion = PoseFusion() if self.use_pose_fusion else None
        self.reset()

    def reset(self, pose=None):
        pose_arr = np.zeros(3, dtype=np.float64)
        if pose is not None:
            pose_arr = np.asarray(pose, dtype=np.float64).reshape(3)

        self._state = np.array(
            [pose_arr[0], pose_arr[1], pose_arr[2], 0.0, 0.0], dtype=np.float64
        )
        self._last_raw_pose = pose_arr.copy()

        if self._pose_fusion is not None:
            self._pose_fusion.x = float(pose_arr[0])
            self._pose_fusion.y = float(pose_arr[1])
            self._pose_fusion.theta = float(pose_arr[2])

        return self.state()

    def _predict_pose(self, v_cmd, w_cmd, dt):
        x, y, theta = self._state[:3]
        dx = float(v_cmd) * np.cos(theta) * dt
        dy = float(v_cmd) * np.sin(theta) * dt
        return np.array(
            [x + dx, y + dy, wrap_angle(theta + float(w_cmd) * dt)],
            dtype=np.float64,
        )

    def _sync_pose_fusion(self, pose):
        if self._pose_fusion is None:
            return
        self._pose_fusion.x = float(pose[0])
        self._pose_fusion.y = float(pose[1])
        self._pose_fusion.theta = float(pose[2])

    def update(
        self,
        raw_pose,
        dt,
        commanded_v=0.0,
        commanded_w=0.0,
        vo_dx=0.0,
        vo_dy=0.0,
        vo_dtheta=0.0,
        vo_conf=0.0,
    ):
        raw_pose = np.asarray(raw_pose, dtype=np.float64).reshape(3)
        dt = max(float(dt), 1e-3)

        delta = raw_pose - self._last_raw_pose
        delta[2] = wrap_angle(delta[2])

        heading = float(self._state[2])
        forward_disp = float(np.cos(heading) * delta[0] + np.sin(heading) * delta[1])
        measured_v = forward_disp / dt
        measured_w = float(delta[2] / dt)

        predicted_pose = self._predict_pose(commanded_v, commanded_w, dt)
        measured_pose = raw_pose.copy()

        if self._pose_fusion is not None:
            has_vo = bool(
                float(vo_conf) > 0.0
                or abs(float(vo_dx)) > 1e-9
                or abs(float(vo_dy)) > 1e-9
                or abs(float(vo_dtheta)) > 1e-9
            )
            if has_vo:
                fused_pose = self._pose_fusion.update(
                    vo_dx=vo_dx,
                    vo_dy=vo_dy,
                    vo_dtheta=vo_dtheta,
                    vo_conf=vo_conf,
                    v_cmd=commanded_v,
                    w_cmd=commanded_w,
                    dt=dt,
                )
                fusion_weight = 0.25 * float(np.clip(vo_conf, 0.0, 1.0))
                measured_pose = np.array(
                    [
                        (1.0 - fusion_weight) * raw_pose[0] + fusion_weight * fused_pose[0],
                        (1.0 - fusion_weight) * raw_pose[1] + fusion_weight * fused_pose[1],
                        blend_angle(raw_pose[2], fused_pose[2], fusion_weight),
                    ],
                    dtype=np.float64,
                )
            else:
                self._sync_pose_fusion(raw_pose)

        pose_blend = float(np.clip(self.pose_blend, 0.0, 1.0))
        x_est = (1.0 - pose_blend) * predicted_pose[0] + pose_blend * measured_pose[0]
        y_est = (1.0 - pose_blend) * predicted_pose[1] + pose_blend * measured_pose[1]
        theta_est = blend_angle(predicted_pose[2], measured_pose[2], pose_blend)

        vel_alpha = float(np.clip(self.vel_alpha, 0.0, 0.999))
        v_est = vel_alpha * float(self._state[3]) + (1.0 - vel_alpha) * measured_v
        w_est = vel_alpha * float(self._state[4]) + (1.0 - vel_alpha) * measured_w

        self._state = np.array([x_est, y_est, theta_est, v_est, w_est], dtype=np.float64)
        self._sync_pose_fusion(self._state[:3])
        self._last_raw_pose = raw_pose.copy()
        return self.state()

    def pose(self):
        return self._state[:3].copy()

    def state(self):
        return self._state.copy()
