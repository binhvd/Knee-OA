"""Round 28: zero-shot cross-dataset evaluation on the Gornale & Patravali
"Digital Knee X-ray Images" dataset (Mendeley t9ndx37v5h).

Why this is the right first experiment. Our own test and auto_test splits
share all 811 auto_test patient IDs -- auto_test is the *same knees* as test
with automatically-detected ROIs instead of manual ones -- so we have never
actually had an independent-patient holdout. Gornale is a genuinely
different cohort (Indian hospitals, PROTEC PRS 500E scanner) versus ours
(OAI, US multi-centre, filenames like 9001400L), so there is no patient
overlap and it is the external validation this project has been missing.

It also answers the prerequisite question for *training* on it: are the two
datasets' KL labels even measuring the same thing? If our model transfers at
something near its home accuracy, protocols are compatible and pooling the
data is worth trying. If it collapses, the labels or the domain differ
enough that pooling would inject noise rather than signal.

Only the 1,464 single-knee 300x162 images are used. The 186 640x161 images
are bilateral -- two knees under one label -- so they are excluded; there is
no way to know which knee a grade refers to.

Aspect ratio is the main domain gap (300x162 = 1.85:1 versus our roughly
square joint crops), so three preprocessing variants are compared rather
than assuming one: direct resize (stretches vertically), letterbox pad
(preserves aspect, shrinks the joint), and centre crop (preserves scale,
discards the sides).
"""
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
GORNALE_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "gornale" / "MedicalExpert-I"
FOLDERS = {0: "0Normal", 1: "1Doubtful", 2: "2Mild", 3: "3Moderate", 4: "4Severe"}
IMG_SIZE = (299, 299)
SINGLE_KNEE_SIZE = (300, 162)


def list_gornale():
    """Single-knee images only, deduplicated by content hash."""
    import hashlib
    from PIL import Image
    paths, labels, seen = [], [], set()
    for grade, folder in FOLDERS.items():
        for p in sorted((GORNALE_ROOT / folder).iterdir()):
            if Image.open(p).size != SINGLE_KNEE_SIZE:
                continue
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            paths.append(str(p))
            labels.append(grade)
    return paths, labels


def _decode(path):
    img = tf.io.read_file(path)
    img = tf.io.decode_png(img, channels=3, dtype=tf.dtypes.uint16)
    img = tf.cast(img, tf.float32)
    # 16-bit files (80 of them) carry a much larger range; normalize to 0-255
    mx = tf.reduce_max(img)
    img = tf.cond(mx > 255.0, lambda: img * (255.0 / mx), lambda: img)
    return img


def make_dataset(paths, mode, batch_size=48):
    def load(path):
        img = _decode(path)
        if mode == "resize":
            img = tf.image.resize(img, IMG_SIZE)
        elif mode == "letterbox":
            img = tf.image.resize_with_pad(img, *IMG_SIZE)
        elif mode == "centercrop":
            h = tf.shape(img)[0]
            img = tf.image.resize_with_crop_or_pad(img, h, h)
            img = tf.image.resize(img, IMG_SIZE)
        return img, 0

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def predict_tta(model, paths, mode):
    ds = make_dataset(paths, mode)
    plain = model.predict(ds, verbose=0)
    flip = model.predict(ds.map(lambda x, y: (tf.image.flip_left_right(x), y)), verbose=0)
    return (plain + flip) / 2.0


def main():
    paths, labels = list_gornale()
    labels = np.array(labels)
    print(f"Gornale single-knee images: {len(paths)}")
    print(f"class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    print("(ours, train+val, for comparison: {0: 2614, 1: 1199, 2: 1728, 3: 863, 4: 200})")

    ckpts = [RESULTS_DIR / "checkpoints_v24" / f"densenet201_299px_fold{f}.keras" for f in range(5)]

    for mode in ("resize", "letterbox", "centercrop"):
        probs = []
        for ckpt in ckpts:
            model = keras.models.load_model(
                ckpt, compile=False, safe_mode=False,
                custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
            )
            probs.append(predict_tta(model, paths, mode))
            keras.backend.clear_session()
        ens = np.mean(probs, axis=0)
        m = metrics_from_probs(labels, ens)
        pred = np.argmax(ens, axis=1)
        print(f"\n===== preprocessing = {mode} =====")
        print(f"round-24 CV ensemble, zero-shot: {m}")
        print("confusion (rows=Gornale label, cols=predicted):")
        print(confusion_matrix(labels, pred, labels=[0, 1, 2, 3, 4]))
        print(f"predicted distribution: {dict(zip(*np.unique(pred, return_counts=True)))}")
        np.savez(RESULTS_DIR / f"gornale_zeroshot_{mode}.npz", probs=ens, labels=labels)

    print("\nreference: same ensemble on our own splits -- test acc 0.7144 / qwk 0.8580,"
          " auto acc 0.7136 / qwk 0.8588")


if __name__ == "__main__":
    main()
