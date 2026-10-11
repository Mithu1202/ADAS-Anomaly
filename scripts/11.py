import cv2
import numpy as np
from ultralytics import YOLO

# ==============================
# CONFIG
# ==============================
VIDEO_PATH = "videoY1.mp4"
OUTPUT_PATH = "output.mp4"
MODEL_PATH = "yolov8n.pt"   # or your trained model

CONF_THRES = 0.3
ALPHA = 0.6   # smoothing factor (0=no smoothing, 1=strong smoothing)

# ==============================
# LOAD MODEL
# ==============================
model = YOLO(MODEL_PATH)

# ==============================
# TEMPORAL STORAGE
# ==============================
prev_boxes = {}

def smooth_boxes(curr_boxes, prev_boxes):
    smoothed = {}

    for i, box in enumerate(curr_boxes):
        x1, y1, x2, y2 = box

        if i in prev_boxes:
            px1, py1, px2, py2 = prev_boxes[i]

            # Exponential Moving Average (EMA)
            x1 = ALPHA * px1 + (1 - ALPHA) * x1
            y1 = ALPHA * py1 + (1 - ALPHA) * y1
            x2 = ALPHA * px2 + (1 - ALPHA) * x2
            y2 = ALPHA * py2 + (1 - ALPHA) * y2

        smoothed[i] = [int(x1), int(y1), int(x2), int(y2)]

    return smoothed

# ==============================
# VIDEO SETUP
# ==============================
cap = cv2.VideoCapture(VIDEO_PATH)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)

# ==============================
# PROCESS LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO inference
    results = model(frame)[0]

    curr_boxes = []

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < CONF_THRES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        curr_boxes.append([x1, y1, x2, y2])

    # Smooth boxes
    smoothed_boxes = smooth_boxes(curr_boxes, prev_boxes)

    # Draw RAW (blue)
    for box in curr_boxes:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, "RAW", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # Draw FILTERED (green)
    for box in smoothed_boxes.values():
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "FILTERED", (x1, y2 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    prev_boxes = smoothed_boxes

    out.write(frame)
    cv2.imshow("Comparison", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()