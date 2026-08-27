"""Round 37: provenance + calibration probe for the user-supplied dataset
(batch_2000, from Google Drive).

Established facts so far: filenames are <5-digit id>K1_<L|R>.tiff, which is
not OAI's 7-digit 9xxxxxx convention, and the user confirms it is not an OAI
subset; there are 1,966 unique images (1,573 train originals + 393 test, plus
712 '_aug_' copies balancing minority grades); patient-level train/test split
is clean; images are single-knee joint crops at ~1000-1600 x 600-800, 16-bit
or 8-bit grayscale.

The one thing that decides whether this data is usable for *training* is
label calibration. Gornale failed that test: our model scored QWK 0.59 but
accuracy 0.32 on it, because Gornale's grade 0/1 corresponds to our grade
2/3, so pooling injected contradictory labels. This runs the identical probe
here. Ordering-transfers-but-calibration-doesn't shows up as high QWK with
low accuracy; genuine protocol compatibility shows up as both being close to
our home numbers (test acc ~0.73, QWK ~0.87).

Only the 393 held-out test originals are probed -- no augmented copies, and
nothing our models could have seen.

Three preprocessing variants are compared because aspect ratio is the main
domain gap, exactly as in round 28.
"""
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from sklearn.metrics import confusion_matrix

from models import BACKBONES
from train_v2 import metrics_from_probs
import train_v9

Image.MAX_IMAGE_PIXELS = None

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
DATA_ROOT = pathlib.Path(__file__).resolve().parent.parent / "data" / "userdata" / "batch_2000"
IMG_SIZE = (299, 299)

CKPTS = {
    "v24_cv": [RESULTS_DIR / "checkpoints_v24" / f"densenet201_299px_fold{f}.keras" for f in range(5)],
    "v25_trainval": [RESULTS_DIR / "checkpoints_v25" / f"densenet201_299px_trainval_seed{s}.keras" for s in range(3)],
}


def list_split(split, include_aug=False):
    paths, labels = [], []
    for g in range(5):
        d = DATA_ROOT / split / f"Grade {g}"
        for p in sorted(d.iterdir()):
            if not include_aug and "_aug_" in p.name:
                continue
            paths.append(str(p))
            labels.append(g)
    return paths, labels


def load_array(path, mode="resize"):
    """TIFF, sometimes 16-bit, so PIL rather than tf.io.decode_png. Per-image
    min-max to 0-255 approximates the windowing our 8-bit OAI PNGs already
    have; without it the 16-bit images land in a completely different range
    from anything the models were trained on."""
    a = np.array(Image.open(path)).astype(np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / max(hi - lo, 1e-6) * 255.0
    img = tf.convert_to_tensor(a)[..., None]
    img = tf.image.grayscale_to_rgb(img)
    if mode == "resize":
        img = tf.image.resize(img, IMG_SIZE)
    elif mode == "letterbox":
        img = tf.image.resize_with_pad(img, *IMG_SIZE)
    elif mode == "centercrop":
        h = tf.shape(img)[0]
        img = tf.image.resize_with_crop_or_pad(img, h, h)
        img = tf.image.resize(img, IMG_SIZE)
    return img


def make_batch(paths, mode, batch_size=32):
    for i in range(0, len(paths), batch_size):
        yield tf.stack([load_array(p, mode) for p in paths[i:i + batch_size]])


def predict_tta(model, paths, mode):
    plain, flip = [], []
    for batch in make_batch(paths, mode):
        plain.append(model.predict(batch, verbose=0))
        flip.append(model.predict(tf.image.flip_left_right(batch), verbose=0))
    return (np.concatenate(plain) + np.concatenate(flip)) / 2.0


def main():
    paths, labels = list_split("test")
    labels = np.array(labels)
    print(f"user dataset test originals: {len(paths)}")
    print(f"class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

    for mode in ("resize", "letterbox", "centercrop"):
        probs = []
        for fam, ckpts in CKPTS.items():
            for ckpt in ckpts:
                model = keras.models.load_model(
                    ckpt, compile=False, safe_mode=False,
                    custom_objects={"preprocess_input": BACKBONES["densenet201"][1]},
                )
                probs.append(predict_tta(model, paths, mode))
                keras.backend.clear_session()
        ens = np.mean(probs, axis=0)
        m = metrics_from_probs(labels, ens)
        pred = np.argmax(ens, axis=1)
        print(f"\n===== preprocessing={mode} =====")
        print(f"our 8-model DenseNet ensemble, zero-shot: {m}")
        print("confusion (rows=their label, cols=our prediction):")
        print(confusion_matrix(labels, pred, labels=[0, 1, 2, 3, 4]))
        np.savez(RESULTS_DIR / f"userdata_zeroshot_{mode}.npz", probs=ens, labels=labels)

    print("\nreference points:")
    print("  our own test set, same models : acc ~0.72  qwk ~0.86")
    print("  Gornale (incompatible labels) : acc 0.318  qwk 0.592")


if __name__ == "__main__":
    main()
