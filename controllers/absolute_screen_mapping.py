from pathlib import Path
import time
import cv2
import mss
import numpy as np

from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.model.kinematics import RobotKinematics

PORT = "/dev/ttyACM0"
URDF = str(Path(__file__).resolve().parents[1] / "models" / "so101_new_calib.urdf")

# Safe robot workspace
X_MIN, X_MAX = 0.15, 0.29
Y_MIN, Y_MAX = -0.10, 0.10
FIXED_Z = -0.024

# Slow safe settings
MAX_STEP = 0.0005
MAX_JOINT_STEP = 1.7
SEND_PERIOD = 0.20
MOVE_THRESH = 0.005

# Screen capture
MONITOR = 1

# Orange detector
LOWER_ORANGE = np.array([5, 80, 80])
UPPER_ORANGE = np.array([25, 255, 255])
MIN_AREA = 80

# Smoothing
ALPHA = 0.25


def obs_to_q(obs):
    return np.array([
        obs["shoulder_pan.pos"],
        obs["shoulder_lift.pos"],
        obs["elbow_flex.pos"],
        obs["wrist_flex.pos"],
        obs["wrist_roll.pos"],
        obs["gripper.pos"],
    ], dtype=float)


def detect_screen_target(sct, monitor, show=True):
    img = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_ORANGE, UPPER_ORANGE)

    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    target = None

    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area > MIN_AREA:
            M = cv2.moments(c)

            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                h, w = frame.shape[:2]
                game_x = cx / w
                game_y = cy / h

                target = game_x, game_y, cx, cy, area

                cv2.circle(frame, (cx, cy), 14, (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"target px=({cx},{cy}) game=({game_x:.3f},{game_y:.3f}) area={area:.0f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )

    if show:
        cv2.imshow("model thinks this is target", frame)
        cv2.imshow("orange mask", mask)
        cv2.waitKey(1)

    return target


def map_game_to_robot(game_x, game_y):
    # game_x: 0 left, 1 right
    # game_y: 0 top, 1 bottom

    target_x = X_MIN + game_y * (X_MAX - X_MIN)

    # right side of screen should become negative robot Y
    target_y = Y_MAX - game_x * (Y_MAX - Y_MIN)

    target_x = np.clip(target_x, X_MIN, X_MAX)
    target_y = np.clip(target_y, Y_MIN, Y_MAX)

    return target_x, target_y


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

    smooth_target_x = T_desired[0, 3]
    smooth_target_y = T_desired[1, 3]

    print("Screen-to-SO101 aim trainer started.")
    print(f"Port: {PORT}")
    print("Press Ctrl+C to stop.")
    print("Press q in the vision window to stop.")

    try:
        while True:
            detected = detect_screen_target(sct, monitor, show=True)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("Stopped from vision window.")
                break

            if detected is None:
                print("No target detected.")
                time.sleep(SEND_PERIOD)
                continue

            game_x, game_y, cx, cy, area = detected

            raw_target_x, raw_target_y = map_game_to_robot(game_x, game_y)

            smooth_target_x = ALPHA * raw_target_x + (1 - ALPHA) * smooth_target_x
            smooth_target_y = ALPHA * raw_target_y + (1 - ALPHA) * smooth_target_y

            target_x = np.clip(smooth_target_x, X_MIN, X_MAX)
            target_y = np.clip(smooth_target_y, Y_MIN, Y_MAX)

            obs = robot.get_observation()
            q_current = obs_to_q(obs)

            T_current = ik.forward_kinematics(q_current[:5]).copy()

            dx = target_x - T_desired[0, 3]
            dy = target_y - T_desired[1, 3]

            dist_desired_to_target = np.hypot(dx, dy)

            if dist_desired_to_target > MAX_STEP:
                dx = dx / dist_desired_to_target * MAX_STEP
                dy = dy / dist_desired_to_target * MAX_STEP

            T_desired[0, 3] += dx
            T_desired[1, 3] += dy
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

            actual_error = np.hypot(
                target_x - T_current[0, 3],
                target_y - T_current[1, 3],
            )

            print(
                f"vision px=({cx},{cy}) game=({game_x:.3f},{game_y:.3f}) area={area:.0f} | "
                f"raw_target=({raw_target_x:+.3f},{raw_target_y:+.3f}) "
                f"smooth_target=({target_x:+.3f},{target_y:+.3f},{FIXED_Z:+.3f}) | "
                f"actual=({T_current[0,3]:+.3f},{T_current[1,3]:+.3f},{T_current[2,3]:+.3f}) "
                f"err={actual_error:.4f}"
            )

            robot.send_action(action)

            time.sleep(SEND_PERIOD)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()