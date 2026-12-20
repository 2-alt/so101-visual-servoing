from pathlib import Path
import cv2
import numpy as np
import time

from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.model.kinematics import RobotKinematics

PORT = "/dev/ttyACM1"
CAM_INDEX = 2
URDF = str(Path(__file__).resolve().parents[1] / "models" / "so101_new_calib.urdf")

# Use your real limits here
X_MIN, X_MAX = 0.10, 0.30
Y_MIN, Y_MAX = -0.09, 0.09
FIXED_Z = -0.014

# Relative aim control
KX = 0.00001   # screen left/right error -> robot Y movement
KY = 0.00001   # screen up/down error -> robot X movement

MAX_ROBOT_STEP = 0.005
MAX_JOINT_STEP = 1.5
SEND_PERIOD = 0.08

AIM_DEADBAND_PX = 20
MIN_AREA = 500


def obs_to_q(obs):
    return np.array([
        obs["shoulder_pan.pos"],
        obs["shoulder_lift.pos"],
        obs["elbow_flex.pos"],
        obs["wrist_flex.pos"],
        obs["wrist_roll.pos"],
        obs["gripper.pos"],
    ], dtype=float)


def detect_red_center(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower1 = np.array([0, 120, 70], dtype=np.uint8)
    upper1 = np.array([10, 255, 255], dtype=np.uint8)
    lower2 = np.array([170, 120, 70], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)

    mask = cv2.bitwise_or(
        cv2.inRange(hsv, lower1, upper1),
        cv2.inRange(hsv, lower2, upper2),
    )

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, mask

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)

    if area < MIN_AREA:
        return None, mask

    M = cv2.moments(c)

    if M["m00"] == 0:
        return None, mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    return (cx, cy), mask


def limit_step(dx, dy, max_step):
    dist = np.hypot(dx, dy)

    if dist > max_step:
        dx = dx / dist * max_step
        dy = dy / dist * max_step

    return dx, dy


def main():
    config = SO101FollowerConfig(port=PORT)
    robot = SOFollower(config)
    robot.connect(calibrate=False)

    ik = RobotKinematics(
        URDF,
        target_frame_name="gripper_frame_link",
        joint_names=[
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
        ],
    )

    cap = cv2.VideoCapture(CAM_INDEX)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open DroidCam camera index {CAM_INDEX}")

    print("Relative DroidCam aim controller started.")
    print("Press q to quit.")

    last_send = 0.0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                continue

            h, w = frame.shape[:2]
            crosshair_x = w // 2
            crosshair_y = h // 2

            center, mask = detect_red_center(frame)

            cv2.drawMarker(
                frame,
                (crosshair_x, crosshair_y),
                (255, 255, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=30,
                thickness=2,
            )

            if center is not None:
                cx, cy = center

                error_x = cx - crosshair_x
                error_y = cy - crosshair_y

                cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
                cv2.line(frame, (crosshair_x, crosshair_y), (cx, cy), (0, 255, 0), 2)

                now = time.time()

                if now - last_send >= SEND_PERIOD:
                    obs = robot.get_observation()
                    q_current = obs_to_q(obs)
                    T_current = ik.forward_kinematics(q_current[:5]).copy()

                    current_x = T_current[0, 3]
                    current_y = T_current[1, 3]

                    if abs(error_x) < AIM_DEADBAND_PX:
                        error_x = 0

                    if abs(error_y) < AIM_DEADBAND_PX:
                        error_y = 0

                    # Your robot convention:
                    # target right  -> robot Y negative
                    # target left   -> robot Y positive
                    # target up     -> robot X positive/front
                    # target down   -> robot X negative/back
                    dx_robot = -KY * error_y
                    dy_robot = -KX * error_x

                    dx_robot, dy_robot = limit_step(dx_robot, dy_robot, MAX_ROBOT_STEP)

                    target_x = np.clip(current_x + dx_robot, X_MIN, X_MAX)
                    target_y = np.clip(current_y + dy_robot, Y_MIN, Y_MAX)

                    T_desired = T_current.copy()
                    T_desired[0, 3] = target_x
                    T_desired[1, 3] = target_y
                    T_desired[2, 3] = FIXED_Z

                    q_target = ik.inverse_kinematics(
                        q_current,
                        T_desired,
                        orientation_weight=0.0,
                    )

                    q_limited = q_current.copy()

                    for i in range(5):
                        delta = q_target[i] - q_current[i]
                        delta = np.clip(delta, -MAX_JOINT_STEP, MAX_JOINT_STEP)
                        q_limited[i] = q_current[i] + delta

                    q_limited[5] = q_current[5]

                    action = {
                        "shoulder_pan.pos": float(q_limited[0]),
                        "shoulder_lift.pos": float(q_limited[1]),
                        "elbow_flex.pos": float(q_limited[2]),
                        "wrist_flex.pos": float(q_limited[3]),
                        "wrist_roll.pos": float(q_limited[4]),
                        "gripper.pos": float(q_limited[5]),
                    }

                    print(
                        f"pixel=({cx},{cy}) "
                        f"err_px=({error_x:+d},{error_y:+d}) "
                        f"step=({dx_robot:+.4f},{dy_robot:+.4f}) "
                        f"target=({target_x:+.3f},{target_y:+.3f},{FIXED_Z:+.3f})"
                    )

                    robot.send_action(action)
                    last_send = now

                cv2.putText(
                    frame,
                    f"err_px=({error_x:+d}, {error_y:+d})",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("relative_droidcam_aim", frame)
            cv2.imshow("mask", mask)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()