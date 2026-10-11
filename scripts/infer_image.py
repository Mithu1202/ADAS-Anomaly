import cv2
from ultralytics import YOLO

model = YOLO("models/hazard_detector3/weights/best.pt")

img = cv2.imread("sam.jpg")
results = model(img, conf=0.35)

cv2.imshow("Hazard Detector", results[0].plot())
cv2.waitKey(0)
cv2.destroyAllWindows()
