import cv2
import os

VIDEO = "videoY.mp4"
OUT_IMG = "data/hazard_detection/images/train"
OUT_LBL = "data/hazard_detection/labels/train"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

cap = cv2.VideoCapture(VIDEO)

frame_id = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id % 20 == 0:
        name = f"neg_{saved:04d}.jpg"

        cv2.imwrite(os.path.join(OUT_IMG, name), frame)

        open(os.path.join(OUT_LBL, name.replace(".jpg",".txt")), "w").close()

        saved += 1

    frame_id += 1

cap.release()

print("Negative samples added:", saved)