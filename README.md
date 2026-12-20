# SO-101 Visual Servoing and Target Tracking
## Hardware Demonstration

https://github.com/user-attachments/assets/f8e1261e-b3dd-4bdd-928a-28960bb2075a

Closed-loop visual target tracking using the physical SO-101 robotic arm.

A hardware-implemented visual servoing system developed and tested on a physical SO-101 robotic manipulator.

The project integrates real-time visual target tracking, homography-based coordinate transformation, inverse kinematics and constrained motion control using the LeRobot framework.

Three control strategies were implemented to explore absolute coordinate mapping, camera-based target tracking and incremental closed-loop visual feedback. Developed for the SO-101 follower arm using [LeRobot](https://github.com/huggingface/lerobot).

## System architecture

```mermaid
flowchart LR
    A[Camera or screen] --> B[HSV segmentation and target detection]
    B --> C[Pixel error or coordinate mapping]
    C --> D[Cartesian target and motion limits]
    D --> E[LeRobot inverse kinematics]
    E --> F[Joint commands]
    F --> G[SO-101 arm]
    G --> H[Joint observations and forward kinematics]
    H --> D
```

The visual outer loop is closed only if the camera or reference responds to physical robot motion. A desktop cursor is not itself an end-effector sensor.

## Implementations

| Source | Approach |
| --- | --- |
| `controllers/relative_droidcam_aim.py` | Camera-based red target tracking relative to an image crosshair, with pixel deadband and bounded planar increments. |
| `controllers/absolute_screen_mapping` | Absolute screen-to-workspace mapping, exponential target smoothing, incremental Cartesian targets and joint-command limits. |
| `controllers/closed_loop_screen_robot.py` | Screen-based orange target and cursor feedback experiment, with incremental Cartesian targets. |
| `calibration/homographclick.py` | Interactive collection of four image landmarks. |
| `calibration/verify_map.py` | Non-actuating planar homography and table-to-robot coordinate visualisation. |

The homography utilities are a separate calibration experiment; the retained controllers do not import them. The relative camera controller uses a configured 20-pixel deadband, 5 mm maximum planar increment, nominal 1.5-degree joint-command increment and 80 ms minimum command interval. These settings are not measured performance or safety guarantees.

## Setup and limitations

Original environment: Ubuntu, Python, SO-101 follower, Feetech servos and LeRobot. Install a compatible LeRobot checkout with the SOFollower and RobotKinematics APIs, then install the additional dependencies:

```bash
python -m pip install -r requirements.txt
```

The exact LeRobot revision and dependency versions have not been recovered. Supply the local calibrated URDF and matching meshes as described in [models/README.md](models/README.md). Set the serial port, camera or monitor index, and recalibrate the workspace and reference coordinates. The calibration scripts have independent hard-coded landmarks; replace them with measurements from the actual setup. Start with the non-actuating calibration tools, not the controllers.

**Hardware caution:** These recovered research prototypes are not validated motion controllers. They can command a physical arm. Verify joint units, calibration, IK dimensions and residuals, absolute joint limits, reachable workspace, monitor-coordinate offsets, collision clearance and stopping procedures before motion. The screen-feedback controller uses global cursor coordinates with a monitor-local capture and requires coordinate alignment; its configured X range is not verified reachable. The controllers do not implement comprehensive collision checks or reliable hardware disconnection. The relative controller may still command Z motion even when planar error is within its deadband. Use a supervised test setup and independent physical stop capability.


## Attribution

LeRobot supplies robot communication and kinematics. The upstream framework, URDF and meshes are not redistributed here.