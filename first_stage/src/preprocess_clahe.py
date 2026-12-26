"""Apply CLAHE (Contrast-Limited Adaptive Histogram Equalization) to every
image in the 224px split, mirroring the directory structure into a new
kneeKL224_clahe tree. CLAHE is the standard preprocessing step in the knee
X-ray / KL-grading literature: it boosts local contrast in the joint-space
region (where the diagnostic signal actually is) without blowing out
contrast globally the way plain histogram equalization does on X-rays with
very uneven exposure.
"""
import pathlib
import sys

import cv2
import numpy as np

SRC_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "KneeXrayData" / "ClsKLData" / "kneeKL224"
DST_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "KneeXrayData" / "ClsKLData" / "kneeKL224_clahe"

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def process_split(split):
    n = 0
    for c in range(5):
        src_dir = SRC_ROOT / split / str(c)
        dst_dir = DST_ROOT / split / str(c)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src_path in sorted(src_dir.glob("*.png")):
            img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
            enhanced = CLAHE.apply(img)
            cv2.imwrite(str(dst_dir / src_path.name), enhanced)
            n += 1
    print(f"{split}: processed {n} images")


def main():
    for split in ["train", "val", "test", "auto_test"]:
        process_split(split)


if __name__ == "__main__":
    main()
