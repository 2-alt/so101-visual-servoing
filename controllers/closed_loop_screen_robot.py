from pathlib import Path
import time
import cv2
import mss
import numpy as np
import pyautogui

from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.model.kinematics import RobotKinematics

PORT = "/dev/ttyACM0"
URDF = str(Path(__file__).resolve().parents[1] / "models" / "so101_new_calib.urdf")

X_MIN, X_MAX = 0.13, 0.48
Y_MIN, Y_MAX = -0.10, 0.10
FIXED_Z = -0.024

MAX_STEP = 0.0015
MAX_JOINT_STEP = 1.7
SEND_PERIOD = 0.10

# Pixel feedback tuning
PIXEL_DEADBAND = 20
K_X = 0.00005   # robot X movement per pixel error
K_Y = 0.00005   # robot Y movement per pixel error

MONITOR = 2

LOWER_ORANGE = np.array([5, 80, 80])
UPPER_ORANGE = np.array([25, 255, 255])
MIN_AREA = 80


def obs_to_q(obs):
    return np.array([
        obs["shoulder_pan.pos"],
        obs["shoulder_lift.pos"],
        obs["elbow_flex.pos"],
        obs["wrist_flex.pos"],
        obs["wrist_roll.pos"],
        obs["gripper.pos"],
    ], dtype=float)


def detect_target(sct, monitor):
    img = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_ORANGE, UPPER_ORANGE)

    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = None

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area > MIN_AREA:
            x, y, w, h = cv2.boundingRect(c)
            tx = x + w // 2
            ty = y + h // 2

            result = tx, ty, area

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.circle(frame, (tx, ty), 6, (0, 255, 0), -1)

    return result, frame, mask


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

    sct = mss.mss()
    monitor = sct.monitors[MONITOR]

    obs = robot.get_observation()
    q_current = obs_to_q(obs)

    T_desired = ik.forward_kinematics(q_current[:5]).copy()
    T_desired[2, 3] = FIXED_Z

    print("Closed-loop screen feedback started.")
    print("Target = orange box.")
    print("Feedback point = actual mouse cursor.")
    print("Press q in vision window or Ctrl+C to stop.")

    try:
        while True:
            detected, frame, mask = detect_target(sct, monitor)

            mouse_x, mouse_y = pyautogui.position()

            cv2.circle(frame, (mouse_x, mouse_y), 8, (255, 0, 255), -1)
            cv2.putText(
                frame,
                f"CURSOR ({mouse_x},{mouse_y})",
                (mouse_x + 15, mouse_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2,
            )

            if detected is None:
                cv2.putText(
                    frame,
                    "NO TARGET",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                )

                cv2.imshow("closed loop vision", frame)
                cv2.imshow("orange mask", mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

                print("No target detected.")
                time.sleep(SEND_PERIOD)
                continue

            target_x_px, target_y_px, area = detected

            error_px_x = target_x_px - mouse_x
            error_px_y = target_y_px - mouse_y

            cv2.line(frame, (mouse_x, mouse_y), (target_x_px, target_y_px), (255, 255, 0), 2)

            cv2.putText(
                frame,
                f"ERROR px=({error_px_x},{error_px_y}) area={area:.0f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 0),
                2,
            )

            cv2.imshow("closed loop vision", frame)
            cv2.imshow("orange mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

            obs = robot.get_observation()
            q_current = obs_to_q(obs)

            T_current = ik.forward_kinematics(q_current[:5]).copy()

            if abs(error_px_x) < PIXEL_DEADBAND and abs(error_px_y) < PIXEL_DEADBAND:
                print(
                    f"LOCKED | error_px=({error_px_x},{error_px_y}) | "
                    f"actual=({T_current[0,3]:+.3f},{T_current[1,3]:+.3f},{T_current[2,3]:+.3f})"
                )
                time.sleep(SEND_PERIOD)
                continue

            # Closed-loop pixel control:
            # target right of cursor  -> robot Y negative/right
            # target left of cursor   -> robot Y positive/left
            # target above cursor     -> robot X positive/forward
            # target below cursor     -> robot X negative/back
            desired_dx = -K_X * error_px_y
            desired_dy = -K_Y * error_px_x

            desired_dx = np.clip(desired_dx, -MAX_STEP, MAX_STEP)
            desired_dy = np.clip(desired_dy, -MAX_STEP, MAX_STEP)

            T_desired[0, 3] += desired_dx
            T_desired[1, 3] += desired_dy
            T_desired[2, 3] = FIXED_Z

            T_desired[0, 3] = np.clip(T_desired[0, 3], X_MIN, X_MAX)
            T_desired[1, 3] = np.clip(T_desired[1, 3], Y_MIN, Y_MAX)

            q_target = ik.inverse_kinematics(
                q_current,
                T_desired,
                orientation_weight=0.0,
            )

            q_limited = q_current.copy()

            # Move only first 4 joints
            for i in range(4):
                delta = q_target[i] - q_current[i]
                delta = np.clip(delta, -MAX_JOINT_STEP, MAX_JOINT_STEP)
                q_limited[i] = q_current[i] + delta

            # Lock wrist roll and gripper
            q_limited[4] = q_current[4]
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
                f"target_px=({target_x_px},{target_y_px}) cursor=({mouse_x},{mouse_y}) "
                f"error=({error_px_x},{error_px_y}) | "
                f"cmd_delta=({desired_dx:+.4f},{desired_dy:+.4f}) | "
                f"desired=({T_desired[0,3]:+.3f},{T_desired[1,3]:+.3f},{T_desired[2,3]:+.3f}) | "
                f"actual=({T_current[0,3]:+.3f},{T_current[1,3]:+.3f},{T_current[2,3]:+.3f})"
            )

            robot.send_action(action)

            time.sleep(SEND_PERIOD)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()