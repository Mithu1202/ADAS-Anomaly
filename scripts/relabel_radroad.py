import os
import shutil


KEEP = {0, 1, 2}
NEW_CLASS_ID = 0

SRC_ROOT = r"C:\Users\mithu\.cache\kagglehub\datasets\rohitsuresh15\radroad-anomaly-detection\versions\3\images"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DST_ROOT = os.path.join(SCRIPT_DIR, "..", "data", "hazard_detection")

def ensure_dirs():
    for s in ["train", "val", "test"]:
        os.makedirs(os.path.join(DST_ROOT, "images", s), exist_ok=True)
        os.makedirs(os.path.join(DST_ROOT, "labels", s), exist_ok=True)

def relabel_split(src_split, dst_split):
    img_src = os.path.join(SRC_ROOT, src_split, "images")
    lbl_src = os.path.join(SRC_ROOT, src_split, "labels")

    img_dst = os.path.join(DST_ROOT, "images", dst_split)
    lbl_dst = os.path.join(DST_ROOT, "labels", dst_split)

    for img_file in os.listdir(img_src):
        if not img_file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        shutil.copy(
            os.path.join(img_src, img_file),
            os.path.join(img_dst, img_file)
        )

        src_label_path = os.path.join(
            lbl_src, img_file.rsplit(".", 1)[0] + ".txt"
        )
        dst_label_path = os.path.join(
            lbl_dst, img_file.rsplit(".", 1)[0] + ".txt"
        )

        if not os.path.exists(src_label_path):
            open(dst_label_path, "w").close()
            continue

        new_lines = []
        with open(src_label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls, *rest = parts
                if int(cls) in KEEP:
                    new_lines.append(
                        f"{NEW_CLASS_ID} " + " ".join(rest)
                    )

        with open(dst_label_path, "w") as f:
            f.write("\n".join(new_lines))

if __name__ == "__main__":
    ensure_dirs()
    relabel_split("train", "train")
    relabel_split("valid", "val")
    relabel_split("test", "test")
    print("Relabeling complete: hazard-only dataset created.")
