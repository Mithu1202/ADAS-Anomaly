from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="config/hazard_data.yaml",
        epochs=80,
        imgsz=640,
        batch=8,
        device=0,
        project="models",
        name="hazard_detector_v8_neg",
        pretrained=True,

        mosaic=0.5,
        close_mosaic=10,
        mixup=0.0,
        fliplr=0.3,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.2,

        patience=20,
        plots=True
    )

if __name__ == "__main__":
    freeze_support()
    main()
