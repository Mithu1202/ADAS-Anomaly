import cv2
import torch
import numpy as np
from ultralytics import YOLO
import os
import sys
import threading
import winsound
import time
from collections import defaultdict, deque

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.road_model import SimpleFastSCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("[INFO] Loading hazard detector (YOLOv8)...")
hazard_model = YOLO("models/hazard_detector1/weights/best.pt")

print("[INFO] Loading road free-space segmenter...")
road_model = SimpleFastSCNN().to(DEVICE)
road_model.load_state_dict(
    torch.load("models/road_segmenter/best.pth", map_location=DEVICE)
)
road_model.eval()

ALPHA = 0.7
GREEN_TH = 0.20
ORANGE_TH = 0.45
ROAD_OVERLAP_TH = 0.35
BOTTOM_GATE = 0.70
PERSIST_FRAMES = 3

RISK_LOW = "LOW RISK (Object Ahead)"
RISK_MED = "MEDIUM RISK (Approaching Object)"
RISK_HIGH = "HIGH RISK (Immediate Hazard)"

CLEAR_HOLD_FRAMES = 12
clear_counter = 0

SOUND_COOLDOWN = 2.0
last_sound_time = 0.0

track_history = defaultdict(lambda: deque(maxlen=PERSIST_FRAMES))

def _beep_async(freq, duration):
    winsound.Beep(freq, duration)

def play_sound(freq, duration=200):
    global last_sound_time
    now = time.time()
    if now - last_sound_time > SOUND_COOLDOWN:
        threading.Thread(
            target=_beep_async,
            args=(freq, duration),
            daemon=True
        ).start()
        last_sound_time = now

def preprocess(frame):
    img = cv2.resize(frame, (384, 384))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
    return img.to(DEVICE)

def get_road_mask(frame):
    inp = preprocess(frame)
    with torch.no_grad():
        pred = road_model(inp)[0, 0]
    mask = (pred > 0.5).cpu().numpy().astype(np.uint8)
    return cv2.resize(mask, (frame.shape[1], frame.shape[0]))

CAMERA_INDEX = 1
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("❌ Could not open camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 1 or fps > 60:
    fps = 20

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

OUTPUT_DIR = "outputs/videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "adas_output_realtime.avi")

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

print("[INFO] Running Open-World ADAS inference (REAL-TIME)...")
print(f"[INFO] Saving output to: {OUTPUT_VIDEO}")

prev_risk = 0.0

frame_count = 0
road_mask_cached = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame_count += 1
    if frame_count % 2 == 0 or road_mask_cached is None:
        road_mask_cached = get_road_mask(frame)

    road_mask = road_mask_cached

    results = hazard_model(frame, conf=0.35, verbose=False)[0]

    risk_now = 0.0
    img_h = frame.shape[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        overlap = road_mask[y1:y2, x1:x2]
        road_overlap_ratio = overlap.sum() / max(1, (x2 - x1) * (y2 - y1))

        if road_overlap_ratio < ROAD_OVERLAP_TH:
            continue

        raw_bottom = y2 / img_h
        bottom_position = max(0.0, (raw_bottom - BOTTOM_GATE) / (1.0 - BOTTOM_GATE))
        bottom_position = min(bottom_position, 1.0)

        risk_box = bottom_position
        risk_now = max(risk_now, risk_box)

        key = (x1 // 80, y1 // 80)
        track_history[key].append(risk_box)

        if len(track_history[key]) < PERSIST_FRAMES:
            continue

        if risk_box >= ORANGE_TH:
            color = (0, 0, 255)
            label = RISK_HIGH
        elif risk_box >= GREEN_TH:
            color = (0, 165, 255)
            label = RISK_MED
        else:
            color = (0, 255, 0)
            label = RISK_LOW

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    risk = ALPHA * prev_risk + (1 - ALPHA) * risk_now
    prev_risk = risk

    if risk >= ORANGE_TH:
        clear_counter = 0
        cv2.putText(frame, "HIGH RISK - BRAKE!", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        play_sound(1200, 300)

    elif risk >= GREEN_TH:
        clear_counter = 0
        cv2.putText(frame, "MEDIUM RISK - CAUTION", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        play_sound(800, 150)

    else:
        clear_counter += 1
        if 0 < clear_counter < CLEAR_HOLD_FRAMES:
            cv2.putText(frame, "HAZARD CLEARED", (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.putText(
        frame,
        "Vision-based ADAS | Scene-level Risk Assessment",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1
    )

    out.write(frame)
    cv2.imshow("Open-World ADAS (Real-Time)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

print("[INFO] Releasing resources...")
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"[DONE] Output saved to: {OUTPUT_VIDEO}")
