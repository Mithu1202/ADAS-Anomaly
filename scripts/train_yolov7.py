import subprocess
from multiprocessing import freeze_support

def main():

    subprocess.run([
        "python",
        "yolov7/train.py",

        "--img","640",
        "--batch","8",
        "--epochs","80",

        "--data","config/hazard_data.yaml",
        "--weights","D:\\research\\adas-anomaly\\yolov7-tiny.pt",

        "--project","models",
        "--name","hazard_detector_v77",

        "--device","0",
        "--workers","2"
    ])

if __name__ == "__main__":
    freeze_support()
    main()