import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"Camera index {i} works")
            cv2.imshow(f"Cam {i}", frame)
            cv2.waitKey(0)
        cap.release()
cv2.destroyAllWindows()
