import cv2
import numpy as np

CAM_INDEX = 2   # change if needed
clicked_points = []

def on_mouse(event, x, y, flags, param):
    global clicked_points
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append([x, y])
        print(f"Clicked: ({x}, {y})")

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError("Could not open camera")

cv2.namedWindow("calib")
cv2.setMouseCallback("calib", on_mouse)

print("Click 4 table corners in order:")
print("1: front-left")
print("2: front-right")
print("3: back-right")
print("4: back-left")
print("Press q to quit")

while True:
    ok, frame = cap.read()
    if not ok:
        continue

    for i, p in enumerate(clicked_points):
        cv2.circle(frame, tuple(p), 6, (0, 255, 0), -1)
        cv2.putText(frame, str(i+1), (p[0] + 8, p[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("calib", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("image_points = np.array(" + repr(np.array(clicked_points, dtype=np.float32).tolist()) + ", dtype=np.float32)")