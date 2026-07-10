import threading
import math
import time
import numpy as np

try:
    from config import (
        IR_ENABLE,
        MAX_V_CMD,
        MAX_W_CMD,
        ROBOT_CMD_DEADBAND_V_MPS,
        ROBOT_CMD_DEADBAND_W_RADPS,
        ROBOT_CMD_MAX_ACC_V_MPS2,
        ROBOT_CMD_MAX_ACC_W_RADPS2,
        ROBOT_CMD_STREAM_HZ,
        ROBOT_CMD_TIMEOUT_S,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        IR_ENABLE,
        MAX_V_CMD,
        MAX_W_CMD,
        ROBOT_CMD_DEADBAND_V_MPS,
        ROBOT_CMD_DEADBAND_W_RADPS,
        ROBOT_CMD_MAX_ACC_V_MPS2,
        ROBOT_CMD_MAX_ACC_W_RADPS2,
        ROBOT_CMD_STREAM_HZ,
        ROBOT_CMD_TIMEOUT_S,
    )

try:
    from robomaster import robot
except Exception as e:
    robot = None
    _ROBOMASTER_IMPORT_ERROR = e
else:
    _ROBOMASTER_IMPORT_ERROR = None


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def slew_towards(current, target, max_delta):
    delta = clamp(target - current, -max_delta, max_delta)
    return current + delta


class RobotInterface:
    """
    Shared-session RoboMaster interface for:
    - chassis motion
    - pose subscription
    - IR distance subscription

    Expects an already-initialized RoboMaster robot instance: ep
    """

    def __init__(self, ep):
        if robot is None:
            raise ImportError(
                "Failed to import RoboMaster SDK. "
                "Install the 'robomaster' package in the active environment."
            ) from _ROBOMASTER_IMPORT_ERROR

        if ep is None:
            raise ValueError("RobotInterface requires a valid initialized 'ep' session.")

        self.ep = ep
        self.chassis = None

        self.last_v = 0.0
        self.last_w = 0.0
        self._target_v = 0.0
        self._target_w = 0.0
        self._applied_v = 0.0
        self._applied_w = 0.0
        self._cmd_period_s = 1.0 / max(float(ROBOT_CMD_STREAM_HZ), 1.0)
        self._cmd_timeout_s = float(max(ROBOT_CMD_TIMEOUT_S, self._cmd_period_s * 1.5))
        self._command_lock = threading.Lock()
        self._drive_lock = threading.Lock()
        self._command_stop = threading.Event()
        self._command_thread = None

        # IR sensor state
        self.sensor = None
        self.ir_distance_m = None
        self._ir_lock = threading.Lock()

        # raw chassis pose state
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_yaw = 0.0   # radians
        self._pose_lock = threading.Lock()
        self._position_ready = threading.Event()
        self._attitude_ready = threading.Event()

        # local pose origin offset
        self.origin_x = 0.0
        self.origin_y = 0.0
        self.origin_yaw = 0.0

        try:
            self.chassis = self.ep.chassis

            # pose subscriptions
            self.chassis.sub_position(freq=20, callback=self._on_position)
            self.chassis.sub_attitude(freq=20, callback=self._on_attitude)

            if IR_ENABLE:
                # IR sensor subscription is optional for pure path-following runs.
                self.sensor = self.ep.sensor
                self.sensor.start()
                self.sensor.sub_distance(freq=10, callback=self._on_distance)

            self._command_thread = threading.Thread(
                target=self._command_worker,
                name="robomaster-command-stream",
                daemon=True,
            )
            self._command_thread.start()

        except Exception as e:
            self.close()
            raise RuntimeError(
                "Failed to initialize shared RoboMaster chassis/sensor interface."
            ) from e

    def _on_position(self, pos_info):
        try:
            x, y, _ = pos_info
            with self._pose_lock:
                self.pose_x = float(x)
                self.pose_y = float(y)
            self._position_ready.set()
        except Exception:
            pass

    def _on_attitude(self, att_info):
        try:
            yaw_deg, _, _ = att_info
            with self._pose_lock:
                self.pose_yaw = float(np.deg2rad(yaw_deg))
            self._attitude_ready.set()
        except Exception:
            pass

    def _on_distance(self, sub_info):
        try:
            distance_mm = float(sub_info[0])
            with self._ir_lock:
                self.ir_distance_m = distance_mm / 1000.0
        except Exception:
            pass

    def get_pose(self):
        with self._pose_lock:
            dx_world = self.pose_x - self.origin_x
            dy_world = self.pose_y - self.origin_y
            c0 = math.cos(self.origin_yaw)
            s0 = math.sin(self.origin_yaw)
            rel_x = c0 * dx_world + s0 * dy_world
            rel_y = -s0 * dx_world + c0 * dy_world
            rel_yaw = wrap_angle(self.pose_yaw - self.origin_yaw)
            return np.array([rel_x, rel_y, rel_yaw], dtype=float)

    def wait_until_ready(self, timeout=2.0):
        ok_pos = self._position_ready.wait(timeout=timeout)
        ok_att = self._attitude_ready.wait(timeout=timeout)
        return ok_pos and ok_att

    def reset_pose(self):
        if not self.wait_until_ready(timeout=2.0):
            raise TimeoutError("Robot pose telemetry is not ready yet.")
        samples = []
        for _ in range(5):
            with self._pose_lock:
                samples.append((self.pose_x, self.pose_y, self.pose_yaw))
            time.sleep(0.05)

        xs = [s[0] for s in samples]
        ys = [s[1] for s in samples]
        yaws = [s[2] for s in samples]

        with self._pose_lock:
            self.origin_x = float(np.median(xs))
            self.origin_y = float(np.median(ys))
            self.origin_yaw = float(np.median(yaws))

    def _drive_speed(self, v, omega):
        with self._drive_lock:
            if self.chassis is None:
                return
            self.chassis.drive_speed(
                x=float(v),
                y=0.0,
                z=float(np.degrees(omega)),  # RoboMaster expects deg/s
                timeout=self._cmd_timeout_s,
            )

    def _command_worker(self):
        last_tick = time.monotonic()
        next_tick = last_tick
        while not self._command_stop.is_set():
            now = time.monotonic()
            dt = max(now - last_tick, 1e-3)
            last_tick = now

            with self._command_lock:
                target_v = self._target_v
                target_w = self._target_w

                max_dv = ROBOT_CMD_MAX_ACC_V_MPS2 * dt
                max_dw = ROBOT_CMD_MAX_ACC_W_RADPS2 * dt
                applied_v = slew_towards(self._applied_v, target_v, max_dv)
                applied_w = slew_towards(self._applied_w, target_w, max_dw)

                if abs(applied_v) < ROBOT_CMD_DEADBAND_V_MPS and abs(target_v) < ROBOT_CMD_DEADBAND_V_MPS:
                    applied_v = 0.0
                if abs(applied_w) < ROBOT_CMD_DEADBAND_W_RADPS and abs(target_w) < ROBOT_CMD_DEADBAND_W_RADPS:
                    applied_w = 0.0

                self._applied_v = applied_v
                self._applied_w = applied_w
                self.last_v = applied_v
                self.last_w = applied_w

            try:
                self._drive_speed(applied_v, applied_w)
            except Exception:
                pass

            next_tick += self._cmd_period_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                self._command_stop.wait(timeout=sleep_s)
            else:
                next_tick = time.monotonic()

    def send_control(self, v, omega):
        if self.chassis is None:
            raise RuntimeError("Robot chassis is not initialized.")

        v = float(np.clip(v, -MAX_V_CMD, MAX_V_CMD))
        omega = float(np.clip(omega, -MAX_W_CMD, MAX_W_CMD))

        with self._command_lock:
            self._target_v = v
            self._target_w = omega

    def get_ir_distance_m(self):
        with self._ir_lock:
            return self.ir_distance_m

    def stop(self):
        try:
            with self._command_lock:
                self._target_v = 0.0
                self._target_w = 0.0
                self._applied_v = 0.0
                self._applied_w = 0.0
                self.last_v = 0.0
                self.last_w = 0.0
            self._drive_speed(0.0, 0.0)
        except Exception:
            pass

    def close(self):
        self._command_stop.set()
        if self._command_thread is not None:
            try:
                self._command_thread.join(timeout=max(0.5, self._cmd_period_s * 4.0))
            except Exception:
                pass

        try:
            if self.chassis is not None:
                try:
                    self.chassis.unsub_position()
                except Exception:
                    pass
                try:
                    self.chassis.unsub_attitude()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            if self.sensor is not None:
                try:
                    self.sensor.unsub_distance()
                except Exception:
                    pass
                try:
                    self.sensor.stop()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            self.stop()
        except Exception:
            pass

        # IMPORTANT:
        # Do NOT close self.ep here because it is shared.
        self.chassis = None
        self.sensor = None
        self.ep = None
