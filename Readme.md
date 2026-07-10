## Autonomous Navigation and Obstacle Avoidance on Robomaster Robot

## Project Purpose

This project implements a complete mobile robot navigation stack for the RoboMaster EP Core.

The system workflow is:

- Read robot state and camera frames.
- Detect obstacles with YOLO.
- Estimate obstacle depth with MiDaS.
- Track obstacles across frames.
- Convert detections into robot/world obstacle positions.
- Build a planning costmap.
- Compute a global route with D\* Lite.
- Smooth the global route.
- Refine it locally with TEB.
- Generate a trackable trajectory.
- Track it with LQR + integral action.
- Apply safety overrides from IR and perception.
- Send final commands to the RoboMaster chassis.
- Visualize the camera overlay and top-down map.

Two main execution modes:

- run_simulation.py for simulation
- run_robot.py for real hardware

## Active Project Root

Use this folder as the active project root: ..\\robomaster

Set this folder as:

- the PyCharm project root
- the source root
- the working directory for run configurations

## Install Python 3.8.8

Python 3.8.8 is the recommended version for this project because it matches the environment used successfully for hardware runs. Using a different version can affect timing, package compatibility, and Robomaster SDK behavior. For more information see Robomaster Developer Guide: <https://robomaster-dev.readthedocs.io/en/latest/python_sdk/installs.html>

- Use a Python 3.8 interpreter.

### Install Requirements

Install dependencies from: ..\\robomaster\\req.txt

- pip install -r req.txt

Main packages already included in req.txt:

- numpy
- scipy
- opencv-python
- matplotlib
- torch
- torchvision
- timm
- ultralytics
- robomaster
- requests
- PyYAML

### Step 6. Confirm Required Assets

Make sure these exist before running anything.

#### YOLO weights

Expected file: ..\\robomaster\\yolo26n_w.pt or ..\\robomaster\\yolo26n.pt or any model you want to use.

#### Optional native YOLO tracking dependency

Install lap if you want native Ultralytics tracking support.

If lap is missing, the system falls back to plain detection plus the local track manager.

### Step 7. Create Run Configurations in PyCharm

#### Simulation configuration

- Script path: ..\\robomaster\\run_simulation.py

Optional arguments:

- \--no-vis (turn of visualization)
- \--max-steps 260 (the robot control cycle is about 10-20 Hz, max step can be from 260- 420)
- \--quiet (reduce console output (prints/log messages))

#### Hardware to PC connection

#### Connect the PC to the robot Wi-Fi (Wi-Fi and Password are provided on the robot)

#### Camera Calibration

- If the camera calibration is wrong (depth estimation error will be large) before running hardware calibrate the camera script ..\\robomaster\\camera_calibration.py
- Use the result from the code to update Camera Calibration Parameters
- Hardware configuration
- Script path: ..\\robomaster\\run_robot.py

Optional arguments (for analyzing the behavior and taking corrective actions):

- \--no-vis (turn off visualization)
- \--dry-run (Run everything without moving the robot)
- \--max-steps 420 (the robot control cycle is about 10-20 Hz)
- \--log-path logs\\hardware_log.csv (for hardware Experiment log)
- \--log-path logs\\simulation_log.csv (for Simulation log)

## Minimal Quick Start

- Install Python 3.8.8.
- Open ..\\robomaster in PyCharm.
- Create or select a Python 3.8 interpreter.
- Install packages from req.txt.
- Make sure yolo26n_w.pt is in the project root.
- Make sure MiDaS is available in the local Torch cache.
- For hardware:
  - connect the RoboMaster EP in ap mode
  - connect the PC to the robot Wi-Fi
- Run:
  - simulation: run_simulation.py
  - hardware: run_robot.py

## Stage by stage (Test Code -Test Odometry- hardware)

If you are new to the project, use this exact order:

- Open the project in PyCharm.
- Install dependencies.
- Verify the YOLO weight file exists.
- Verify the MiDaS local cache exists.
- Run run_simulation.py. (check if the code is working)
- Run run_robot.py --dry-run. (Check the camera, YOLO, and MiDas)
- Verify the camera overlay opens.
- Verify IR readings change when an object is brought close.
- Run a short single-goal hardware test. (3 m ahead test is enough)
- Only then start changing planner or safety parameters.

## Project Structure

### Project root

- **config.py  
   **Central configuration file. Contains robot geometry, planner gains, thresholds, vision settings, safety limits, and runtime defaults.
- **run_robot.py**  
   Main real hardware entry point. Builds the full runtime stack and executes control on the robot.
- **run_simulation.py**  
   Simulation entry point. Runs the same navigation stack on a simulated world.
- **yolo26n_w.pt (downloaded from Kaggle)**
- **yolo26n.pt (downloaded from Ultralytics)**
- **camera_calibration.py**

Camera calibration: Identify camera intrinsics and lens distortion coefficients.

### control

- **control/lqr_tracker.py**  
   LQR + integral tracking controller. Computes v and w corrections from tracking error.
- **control/tracking.py**  
   Track management and association logic. Handles ID persistence and ByteTrack-style matching.

### localization

- **localization/state_estimator.py**  
   Main state estimation used by the live stack. Estimates pose and velocity from robot state and motion updates.
- **localization/pose_fusion.py**  
   Pose fusion helper utilities. Supports optional fusion behavior.

### mapping

- **mapping/global_costmap.py**  
   Occupancy and cost grid representation for planning.
- **mapping/local_dynamic_costmap.py**  
   Local obstacle and dynamic cost handling.
- **mapping/perception_map_fusion.py**  
   Fuses perceived obstacles into the planning map.

### perception

- **perception/models.py**  
   YOLO and MiDaS model loading. Raw detection and depth estimation.
- **perception/depth.py**  
   Depth sampling helper. Robust median sampling from the inner part of a bounding box.
- **perception/geometry.py**  
   Projection and coordinate conversion utilities. Camera pixel to robot/world geometry.
- **perception/obstacle_pipeline.py**  
   Full perception stack: detection, tracking, depth fusion, obstacle sizing, dynamic/static labeling, and planning relevance.
- **Perception/ego_motion.py**

Ego-motion compensation helper: frame-to-frame motion correction utilities. Uses robot pose and velocity to compensate detections/boxes across camera frames for stable obstacle tracking.

### planning

- **planning/dstar_lite.py**  
   Global grid planner.
- **planning/global_path_smoother.py**  
   Post-processing for the D\* route: shortcutting, smoothing, and resampling.
- **planning/teb_local_planner.py**  
   Local planner that deforms the path around obstacles.
- **planning/trajectory_utils.py**  
   Timed trajectory generation, smoothing helpers, and reference sampling.
- **planning/velocity_profiler.py**  
   Acceleration-limited command smoothing.
- **planning/navigation_stack.py**  
   Core orchestrator of the entire navigation pipeline. Main planning/control bridge.

### robot

- **robot/sdk_session.py**  
   RoboMaster SDK session and connection handling.
- **robot/robot_io.py**  
   Camera and sensor I/O wrappers.
- **robot/robot_interface.py**  
   Robot motion command interface, command streaming, and chassis interaction.

### safety

- **safety/safety_supervisor.py  
   **Highest-level motion safety override logic. Handles IR stop/reverse/recheck and collision crawl.

### simulation

- **simulation/sim_world.py**  
   Simulated robot world, obstacles, goal, and progression.

### utils

- **utils/run_logger.py**  
   CSV logging helper for hardware and simulation runs.

### visualization

- **visualization/navigation_overlay.py**  
   Camera overlay and top-down map overlay, including debug perception visualization.