class RoboMasterSession:
    """Small owner for a RoboMaster SDK session."""

    def __init__(self, conn_type="ap"):
        try:
            from robomaster import robot as rm_robot
        except Exception as exc:  # pragma: no cover - depends on local SDK install
            raise RuntimeError(
                "RoboMaster SDK is not installed in the active Python environment. "
                "Install the 'robomaster' package inside Python 3.8 before running on the robot."
            ) from exc

        self._rm_robot = rm_robot
        self.ep = self._rm_robot.Robot()
        self.ep.initialize(conn_type=conn_type)

    def close(self):
        if self.ep is not None:
            try:
                self.ep.close()
            finally:
                self.ep = None
