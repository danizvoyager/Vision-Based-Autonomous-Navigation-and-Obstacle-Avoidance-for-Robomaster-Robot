import cv2
import numpy as np
from robomaster import robot

# -------------------------
# PARAMETERS
# -------------------------

CHECKERBOARD = (9, 6)
square_size = 0.02  # meters

MAX_SAMPLES = 20

# termination criteria
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# -------------------------
# INIT ROBOT CAMERA
# -------------------------

ep_robot = robot.Robot()
ep_robot.initialize(conn_type="ap")

camera = ep_robot.camera
camera.start_video_stream(display=False)

# -------------------------
# OBJECT POINTS
# -------------------------

objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []
imgpoints = []

print("📸 Move the chessboard in front of camera...")

# -------------------------
# MAIN LOOP
# -------------------------

while len(objpoints) < MAX_SAMPLES:

    frame = camera.read_cv2_image(strategy="newest")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    display = frame.copy()

    if ret:
        corners2 = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

        cv2.drawChessboardCorners(display, CHECKERBOARD, corners2, ret)

        # store sample only if stable
        if len(objpoints) == 0 or np.linalg.norm(corners2 - imgpoints[-1]) > 5:
            objpoints.append(objp)
            imgpoints.append(corners2)

            print(f"✅ Sample collected: {len(objpoints)}/{MAX_SAMPLES}")

    cv2.putText(display,
                f"Samples: {len(objpoints)}/{MAX_SAMPLES}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.imshow("Auto Calibration", display)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()

# -------------------------
# CALIBRATION
# -------------------------

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

np.savez("camera_calibration.npz",
         camera_matrix=mtx,
         dist_coeffs=dist)

print("Calibration Complete!")
print("Camera Matrix:\n", mtx)
print("Distortion:\n", dist)

# -------------------------
# CLEANUP
# -------------------------

camera.stop_video_stream()
ep_robot.close()