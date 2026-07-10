try:
    from robomaster import robot
except Exception as e:
    robot = None
    _ROBOMASTER_IMPORT_ERROR = e
else:
    _ROBOMASTER_IMPORT_ERROR = None


class RoboMasterCamera:
    """
    Shared-session RoboMaster camera wrapper.

    Expects an already-initialized RoboMaster robot instance: ep
    """

    def __init__(self, ep):
        if robot is None:
            raise ImportError(
                "Failed to import RoboMaster SDK. "
                "Install the 'robomaster' package in the active environment."
            ) from _ROBOMASTER_IMPORT_ERROR

        if ep is None:
            raise ValueError("RoboMasterCamera requires a valid initialized 'ep' session.")

        self.ep = ep
        self.camera = None

        try:
            self.camera = self.ep.camera
            self.camera.start_video_stream(display=False)

            first_frame = self.camera.read_cv2_image(strategy="newest")
            if first_frame is None:
                raise RuntimeError(
                    "RoboMaster camera stream started, but no frame was received."
                )

        except Exception as e:
            self.close()
            raise RuntimeError(
                "Failed to initialize shared RoboMaster camera stream."
            ) from e

    def get_frame(self):
        if self.camera is None:
            raise RuntimeError("RoboMaster camera is not initialized.")

        frame = self.camera.read_cv2_image(strategy="newest")
        if frame is None:
            raise RuntimeError("RoboMaster camera failed to provide a frame.")
        return frame

    def close(self):
        try:
            if self.camera is not None:
                self.camera.stop_video_stream()
        except Exception:
            pass

        # IMPORTANT:
        # Do NOT close self.ep here because it is shared.
        self.camera = None
        self.ep = None
