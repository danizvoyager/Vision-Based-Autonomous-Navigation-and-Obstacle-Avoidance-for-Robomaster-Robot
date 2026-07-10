try:
    from config import ACC_V, ACC_W, MAX_V_CMD, MAX_W_CMD, MIN_V
except ImportError:  # pragma: no cover - package fallback
    from ..config import ACC_V, ACC_W, MAX_V_CMD, MAX_W_CMD, MIN_V


def clamp(x, xmin, xmax):
    return max(xmin, min(xmax, x))


class VelocityProfiler:
    """
    Jerk-limited profiler for linear and angular velocity.

    State tracked:
    - current commanded velocity
    - current commanded acceleration

    Inputs:
    - target velocity from planner
    - dt

    Output:
    - smoothed velocity command
    """

    def __init__(
        self,
        max_v=MAX_V_CMD,
        max_w=MAX_W_CMD,
        min_v=MIN_V,
        max_acc_v=ACC_V,
        max_acc_w=ACC_W,
        max_jerk_v=2.00,
        max_jerk_w=8.00,
    ):
        self.min_v = float(min_v)
        self.max_v = float(max_v)
        self.max_w = float(max_w)

        self.max_acc_v = float(max_acc_v)
        self.max_acc_w = float(max_acc_w)

        self.max_jerk_v = float(max_jerk_v)
        self.max_jerk_w = float(max_jerk_w)

        self.v = 0.0
        self.w = 0.0
        self.a_v = 0.0
        self.a_w = 0.0

    def reset(self, v=0.0, w=0.0):
        self.v = float(v)
        self.w = float(w)
        self.a_v = 0.0
        self.a_w = 0.0

    def _update_1d(self, x, a, x_target, dt, min_x, max_x, max_a, max_j):
        # velocity error
        err = x_target - x

        # desired acceleration to reduce the error
        a_des = err / max(dt, 1e-6)

        # clamp desired acceleration
        a_des = clamp(a_des, -max_a, max_a)

        # jerk-limit the acceleration change
        da = a_des - a
        da_max = max_j * dt
        da = clamp(da, -da_max, da_max)

        a_new = a + da
        a_new = clamp(a_new, -max_a, max_a)

        # integrate velocity
        x_new = x + a_new * dt
        x_new = clamp(x_new, min_x, max_x)

        return x_new, a_new

    def update(self, v_target, w_target, dt):
        v_target = clamp(float(v_target), self.min_v, self.max_v)
        w_target = clamp(float(w_target), -self.max_w, self.max_w)

        self.v, self.a_v = self._update_1d(
            self.v, self.a_v, v_target, dt,
            self.min_v, self.max_v, self.max_acc_v, self.max_jerk_v
        )

        self.w, self.a_w = self._update_1d(
            self.w, self.a_w, w_target, dt,
            -self.max_w, self.max_w, self.max_acc_w, self.max_jerk_w
        )

        return self.v, self.w
