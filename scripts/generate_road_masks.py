import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAZARD_DATA = os.path.join(BASE_DIR, "..", "data", "hazard_detection")
ROAD_DATA = os.path.join(BASE_DIR, "..", "data", "road_segmentation")

SPLITS = ["train", "val", "test"]

def ensure_dirs():
    for s in SPLITS:
        os.makedirs(os.path.join(ROAD_DATA, "images", s), exist_ok=True)
        os.makedirs(os.path.join(ROAD_DATA, "masks", s), exist_ok=True)

def generate_masks_for_split(split):
    img_dir = os.path.join(HAZARD_DATA, "images", split)
    lbl_dir = os.path.join(HAZARD_DATA, "labels", split)

    out_img_dir = os.path.join(ROAD_DATA, "images", split)
    out_msk_dir = os.path.join(ROAD_DATA, "masks", split)

    for img_name in os.listdir(img_dir):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(lbl_dir, img_name.rsplit(".", 1)[0] + ".txt")

        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        mask = np.ones((h, w), dtype=np.uint8) * 255

        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, xc, yc, bw, bh = map(float, parts)

                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)

                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    mask[y1:y2, x1:x2] = 0

        cv2.imwrite(os.path.join(out_img_dir, img_name), img)
        cv2.imwrite(os.path.join(out_msk_dir, img_name), mask)

def main():
    ensure_dirs()
    for s in SPLITS:
        print(f"Generating masks for {s}...")
        generate_masks_for_split(s)
    print("Road free-space mask generation complete.")

if __name__ == "__main__":
    main()
