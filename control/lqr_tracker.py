import numpy as np
from scipy.linalg import solve_continuous_are

try:
    from config import (
        LQI_INTEGRAL_C,
        LQI_INTEGRATOR_CLAMP,
        LQI_INTEGRATOR_LEAK,
        MAX_V,
        MAX_W,
        MIN_V,
        Q_LQI,
        R_LQI,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        LQI_INTEGRAL_C,
        LQI_INTEGRATOR_CLAMP,
        LQI_INTEGRATOR_LEAK,
        MAX_V,
        MAX_W,
        MIN_V,
        Q_LQI,
        R_LQI,
    )


class LQITracker:
    def __init__(self, q=None, r=None, ci=None, integrator_clamp=None, integrator_leak=LQI_INTEGRATOR_LEAK):
        self.Q = np.array(Q_LQI if q is None else q, dtype=np.float64)
        self.R = np.array(R_LQI if r is None else r, dtype=np.float64)
        self.Ci = np.array(LQI_INTEGRAL_C if ci is None else ci, dtype=np.float64)
        self.integrator_clamp = np.array(
            LQI_INTEGRATOR_CLAMP if integrator_clamp is None else integrator_clamp,
            dtype=np.float64,
        ).reshape(-1)
        self.integrator_leak = float(np.clip(integrator_leak, 0.0, 1.0))
        self.integral_state = np.zeros(self.Ci.shape[0], dtype=np.float64)
        self._gain_cache = {}

    @staticmethod
    def linearized_matrices(v_ref, w_ref):
        v_design = float(np.sign(v_ref) * max(abs(v_ref), 0.05))
        w_design = float(w_ref)
        a = np.array(
            [
                [0.0, w_design, 0.0],
                [-w_design, 0.0, v_design],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        b = np.array(
            [
                [-1.0, 0.0],
                [0.0, 0.0],
                [0.0, -1.0],
            ],
            dtype=np.float64,
        )
        return a, b

    def _gain_key(self, v_ref, w_ref):
        return (round(float(v_ref), 2), round(float(w_ref), 2))

    def lqi_gain(self, a, b):
        n = a.shape[0]
        p = self.Ci.shape[0]
        m = b.shape[1]

        a_aug = np.block(
            [
                [a, np.zeros((n, p), dtype=np.float64)],
                [-self.Ci, np.zeros((p, p), dtype=np.float64)],
            ]
        )
        b_aug = np.vstack([b, np.zeros((p, m), dtype=np.float64)])

        p_care = solve_continuous_are(a_aug, b_aug, self.Q, self.R)
        k = np.linalg.solve(self.R, b_aug.T @ p_care)
        return k[:, :n], k[:, n:]

    def _cached_gains(self, v_ref, w_ref):
        key = self._gain_key(v_ref, w_ref)
        gains = self._gain_cache.get(key)
        if gains is not None:
            return gains

        a, b = self.linearized_matrices(v_ref, w_ref)
        try:
            gains = self.lqi_gain(a, b)
        except np.linalg.LinAlgError:
            gains = (
                np.array(
                    [
                        [1.20, 0.00, 0.00],
                        [0.00, 2.20, 1.10],
                    ],
                    dtype=np.float64,
                ),
                np.array(
                    [
                        [0.18, 0.00],
                        [0.00, 0.22],
                    ],
                    dtype=np.float64,
                ),
            )
        self._gain_cache[key] = gains
        return gains

    def reset(self):
        self.integral_state[:] = 0.0

    def reset_integrator(self):
        self.reset()

    def compute_control(self, err_robot_frame, v_ref, w_ref, dt):
        err = np.asarray(err_robot_frame, dtype=np.float64).reshape(3, 1)
        kx, ki = self._cached_gains(v_ref, w_ref)

        candidate_integral = self.integrator_leak * self.integral_state - (self.Ci @ err).reshape(-1) * float(dt)
        candidate_integral = np.clip(candidate_integral, -self.integrator_clamp, self.integrator_clamp)

        du = -kx @ err - ki @ candidate_integral.reshape(-1, 1)
        u_unsat = np.array([float(v_ref), float(w_ref)], dtype=np.float64) + du.reshape(-1)
        u_sat = u_unsat.copy()
        u_sat[0] = np.clip(u_sat[0], MIN_V, MAX_V)
        u_sat[1] = np.clip(u_sat[1], -MAX_W, MAX_W)

        sat_error = float(np.linalg.norm(u_unsat - u_sat))
        if sat_error < 1e-6:
            self.integral_state = candidate_integral
        else:
            self.integral_state *= self.integrator_leak

        debug = {
            "Kx": kx,
            "Ki": ki,
            "integral_state": self.integral_state.copy(),
            "u_unsat": u_unsat,
        }
        return float(u_sat[0]), float(u_sat[1]), debug


LQRTracker = LQITracker
