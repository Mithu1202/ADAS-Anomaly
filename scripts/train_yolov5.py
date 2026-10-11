import subprocess
from multiprocessing import freeze_support

def main():

    subprocess.run([
        "python",
        "yolov5/train.py",

        "--img","640",
        "--batch-size","8",
        "--epochs","80",

        "--data","config/hazard_data.yaml",
        "--weights","yolov5n.pt",

        "--project","models",
        "--name","hazard_detector_v5",

        "--device","0",
        "--patience","20"
    ])

if __name__ == "__main__":
    freeze_support()
    main()