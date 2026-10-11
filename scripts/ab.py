import cv2
import numpy as np
import os

# -------------------------------
# CONFIG
# -------------------------------
INPUT_IMAGE = r"D:\research\adas-anomaly\abc.png"
OUTPUT_IMAGE = "outputs/augmentation_examples.png"
os.makedirs("outputs", exist_ok=True)

# -------------------------------
# AUGMENTATIONS
# -------------------------------
def rotate_image(img, angle=20):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def adjust_brightness_contrast(img, alpha=1.2, beta=30):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

def horizontal_flip(img):
    return cv2.flip(img, 1)

def scale_image(img, scale=0.85):
    h, w = img.shape[:2]
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas = np.zeros_like(img)
    y_offset = (h - resized.shape[0]) // 2
    x_offset = (w - resized.shape[1]) // 2
    canvas[
        y_offset:y_offset + resized.shape[0],
        x_offset:x_offset + resized.shape[1]
    ] = resized
    return canvas

# -------------------------------
# MAIN
# -------------------------------
img = cv2.imread(INPUT_IMAGE)
if img is None:
    raise FileNotFoundError("Input image not found")

# Resize to consistent size
img = cv2.resize(img, (640, 384))

# Generate augmented versions
aug_original = img
aug_flip = horizontal_flip(img)
aug_rotate = rotate_image(img, angle=20)
aug_bright = adjust_brightness_contrast(img, alpha=1.2, beta=30)
aug_scale = scale_image(img, scale=0.85)

# Combine horizontally (NO TEXT OVERLAY)
combined = np.hstack([
    aug_original,
    aug_flip,
    aug_rotate,
    aug_bright,
    aug_scale
])

# Save
cv2.imwrite(OUTPUT_IMAGE, combined)
print(f"[OK] Augmentation visualization saved to {OUTPUT_IMAGE}")
