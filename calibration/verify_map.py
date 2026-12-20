import cv2
import numpy as np

CAM_INDEX = 2  # change if needed

# Clicked image points
image_points = np.array([
    [25.0, 73.0],
    [621.0, 117.0],
    [573.0, 399.0],
    [58.0, 419.0],
], dtype=np.float32)

# Real table coordinates in meters, centered at table origin
# Point order must match the clicked image points
table_points = np.array([
    [-0.05, -0.20],  # point 1
    [-0.05,  0.20],  # point 2
    [ 0.05,  0.20],  # point 3
    [ 0.05, -0.20],  # point 4
], dtype=np.float32)

# Shift/scaling from table-centered coords into robot-friendly coords
X_OFFSET = 0.26
Y_SCALE = 0.5

# Safe robot-space display clamp
X_MIN, X_MAX = 0.22, 0.30
Y_MIN, Y_MAX = -0.10, 0.10

H = cv2.getPerspectiveTransform(image_points, table_points)


def pixel_to_table(u, v):
    p = np.array([[[u, v]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(p, H)
    x_table, y_table = mapped[0, 0]
    return float(x_table), float(y_table)


def table_to_robot(x_table, y_table):
    x_robot = X_OFFSET + x_table
    y_robot = y_table * Y_SCALE
    return x_robot, y_robot


def detect_red_center(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower1 = np.array([0, 120, 70], dtype=np.uint8)
    upper1 = np.array([10, 255, 255], dtype=np.uint8)
    lower2 = np.array([170, 120, 70], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 300:
        return None, mask

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy), mask


def draw_reference_points(frame):
    labels = ["P1", "P2", "P3", "P4"]
    for i, pt in enumerate(image_points.astype(int)):
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(frame, (x, y), 6, (255, 255, 0), -1)
        cv2.putText(
            frame,
            labels[i],
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )


cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAM_INDEX}")

print("Mapping verification running. Press q to quit.")
print("Move the red target around and watch the printed coordinates.")

while True:
    ok, frame = cap.read()
    if not ok:
        continue

    draw_reference_points(frame)

    center, mask = detect_red_center(frame)

    if center is not None:
        cx, cy = center

        x_table, y_table = pixel_to_table(cx, cy)
        x_robot, y_robot = table_to_robot(x_table, y_table)

        x_robot_clamped = float(np.clip(x_robot, X_MIN, X_MAX))
        y_robot_clamped = float(np.clip(y_robot, Y_MIN, Y_MAX))

        cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)

        cv2.putText(
            frame,
            f"pixel=({cx},{cy})",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"table=({x_table:.3f}, {y_table:.3f}) m",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"robot=({x_robot:.3f}, {y_robot:.3f}) m",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"clamped=({x_robot_clamped:.3f}, {y_robot_clamped:.3f}) m",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        print(
            f"pixel=({cx:>3},{cy:>3})  "
            f"table=({x_table:+.3f}, {y_table:+.3f}) m  "
            f"robot=({x_robot:+.3f}, {y_robot:+.3f}) m  "
            f"clamped=({x_robot_clamped:+.3f}, {y_robot_clamped:+.3f}) m"
        )

    cv2.imshow("mapping_verify", frame)
    cv2.imshow("mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()