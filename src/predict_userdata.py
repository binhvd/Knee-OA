"""Inference for the batch_2000 dataset model (round 40/41).

Ensemble of 7 DenseNet201 members, all OAI-pretrained and then fine-tuned on
the batch_2000 training split: 5 patient-grouped cross-validation folds plus
2 full-train seeds. Predictions are horizontal-flip TTA-averaged per member,
then averaged across members, matching how the reported numbers were produced.

Held-out performance on the 393-image batch_2000 test split:
accuracy 0.613, macro F1 0.595, QWK 0.848.

Usage:
    python src/predict_userdata.py <image-or-directory> [more paths ...]

Accepts TIFF/PNG/JPEG, 8- or 16-bit, any size; images are min-max normalised
and resized to 299x299 the same way the training data was prepared. Prints one
line per image with the predicted KL grade and per-grade probabilities, and
writes predictions.csv alongside.
"""
import csv
import pathlib
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

from models import BACKBONES

Image.MAX_IMAGE_PIXELS = None

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
IMG_SIZE = (299, 299)
EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

MEMBERS = (
    [RESULTS_DIR / "checkpoints_v40" / f"densenet201_299px_userfold{f}.keras" for f in range(5)]
    + [RESULTS_DIR / "checkpoints_v38" / f"densenet201_299px_oaipre_seed{s}.keras" for s in range(2)]
)


def load_image(path):
    """Mirror the training-time preparation: collapse to one channel, per-image
    min-max to 0-255 (16-bit inputs otherwise land far outside the range the
    models were trained on), replicate to RGB, resize to 299x299."""
    a = np.array(Image.open(path)).astype(np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / max(hi - lo, 1e-6) * 255.0
    img = tf.convert_to_tensor(a)[..., None]
    img = tf.image.grayscale_to_rgb(img)
    return tf.image.resize(img, IMG_SIZE)


def collect(args):
    paths = []
    for a in args:
        p = pathlib.Path(a)
        if p.is_dir():
            paths += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS)
        elif p.suffix.lower() in EXTS:
            paths.append(p)
    return paths


def predict(paths, batch_size=32):
    total = None
    n_members = 0
    for ckpt in MEMBERS:
        if not ckpt.exists():
            print(f"  (skipping missing member {ckpt.name})", file=sys.stderr)
            continue
        model = keras.models.load_model(
            ckpt, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": BACKBONES["densenet201"][1]},
        )
        out = []
        for i in range(0, len(paths), batch_size):
            batch = tf.stack([load_image(p) for p in paths[i:i + batch_size]])
            plain = model.predict(batch, verbose=0)
            flip = model.predict(tf.image.flip_left_right(batch), verbose=0)
            out.append((plain + flip) / 2.0)
        probs = np.concatenate(out)
        total = probs if total is None else total + probs
        n_members += 1
        keras.backend.clear_session()
    if not n_members:
        raise SystemExit("no ensemble members found -- expected checkpoints in results/checkpoints_v40 and _v38")
    return total / n_members


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    paths = collect(sys.argv[1:])
    if not paths:
        raise SystemExit("no images found")
    print(f"predicting {len(paths)} image(s) with {sum(c.exists() for c in MEMBERS)} ensemble members\n")

    probs = predict(paths)
    out_csv = pathlib.Path("predictions.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "predicted_KL_grade", "confidence"] + [f"p_grade{g}" for g in range(5)])
        for p, pr in zip(paths, probs):
            g = int(np.argmax(pr))
            print(f"{p.name:40s} grade {g}  conf={pr[g]:.3f}  [{' '.join(f'{x:.3f}' for x in pr)}]")
            w.writerow([str(p), g, f"{pr[g]:.4f}"] + [f"{x:.4f}" for x in pr])
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
