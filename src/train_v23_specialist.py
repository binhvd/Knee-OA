"""Round 23: a dedicated grade-0-vs-1 binary specialist.

Round 21's error analysis found the round-11 ensemble's dominant failure is
grade 1 (recall 0.294; 139 of 296 grade-1 test images predicted as grade 0 --
8.4% of the whole test set). Round 22 then showed that no per-class
rescaling of the ensemble's probabilities fixes it: the accuracy-optimal
correction actually *suppresses* grade 1 further, because grade 1 sits
between two much larger classes and every grade-1 image recovered costs
roughly one grade-0/2 image. That makes it a feature-separability problem,
not a decision-rule problem -- so the fix has to change the features.

This trains a binary DenseNet201 on grades 0 and 1 only (3,332 train
images), at 299px. Rationale for the resolution: grade 0 vs 1 is the
subtlest distinction in the whole KL scale ("no osteophytes" vs "doubtful
osteophytes / possible joint-space narrowing"), so it is exactly the
boundary that should benefit most from the finer detail, and 299px won
round 9. Devoting a full backbone to one boundary lets it spend capacity
that the 5-class models must split across four boundaries at once.

The decisive test is NOT the gated system's accuracy -- round 22 showed
accuracy is maximized by abandoning grade 1, so that metric is rigged
against any honest attempt to find grade-1 cases. The decisive test is
whether the specialist *discriminates* 0 from 1 better than the 5-class
ensemble does, measured by ROC-AUC on the 0/1 subproblem, which is
threshold-free. If the specialist's AUC is not clearly higher, the idea
fails regardless of how the gate is tuned.
"""
import json
import pathlib
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

from models import BACKBONES, unfreeze_for_finetune
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v23"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v23.jsonl"
CACHE_PATH = RESULTS_DIR / "ensemble_probs.npz"
CKPT_PATH = CKPT_DIR / "densenet201_299px_grade01_specialist.keras"

IMG_SIZE = (299, 299)
BATCH_SIZE = 48


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def list_split_binary(split):
    """Grades 0 and 1 only, in the same per-class sorted order the full
    5-class list_split uses, so indices stay comparable."""
    paths, labels = [], []
    for c in (0, 1):
        d = train_v9.DATA_ROOT / split / str(c)
        for p in sorted(d.glob("*.png")):
            paths.append(str(p))
            labels.append(c)
    return paths, labels


def build_binary_model():
    ctor, preprocess = BACKBONES["densenet201"]
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.RandomRotation(0.015, fill_mode="constant", fill_value=0.0)(inputs)
    x = layers.Lambda(preprocess)(x)
    base = ctor(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(2, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def binary_class_weights(labels):
    counts = [labels.count(0), labels.count(1)]
    total = sum(counts)
    return {i: total / (2 * c) for i, c in enumerate(counts)}


def train_specialist(epochs_head=15, epochs_ft=45):
    train_paths, train_labels = list_split_binary("train")
    val_paths, val_labels = list_split_binary("val")
    print(f"specialist train size: {len(train_paths)} (grade0={train_labels.count(0)}, grade1={train_labels.count(1)})")

    train_ds = train_v9.make_dataset(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = train_v9.make_dataset(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = binary_class_weights(train_labels)

    model, base = build_binary_model()
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    model.save(CKPT_PATH)
    keras.backend.clear_session()
    return train_time


def metrics_5class(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def main():
    if not CKPT_PATH.exists():
        train_time = train_specialist()
        print(f"specialist trained in {train_time:.1f}s")
    else:
        print(f"reusing existing specialist checkpoint {CKPT_PATH}")

    cache = np.load(CACHE_PATH)
    ens = {s: cache[s] for s in ("test", "auto")}
    labels = {s: cache[f"{s}_labels"] for s in ("test", "auto")}

    model = keras.models.load_model(
        CKPT_PATH, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    spec_probs = {}
    for split, split_name in (("test", "test"), ("auto", "auto_test")):
        paths, _ = train_v9.list_split(split_name)
        spec_probs[split] = train_v9.predict_tta(model, paths)
    keras.backend.clear_session()

    print("\n===== (A) DECISIVE TEST: 0-vs-1 discrimination on true-0/1 images =====")
    for split in ("test", "auto"):
        y = labels[split]
        mask = (y <= 1)
        y01 = y[mask]
        # ensemble's implied 0-vs-1 score, renormalized over just those two classes
        e = ens[split][mask]
        ens_score = e[:, 1] / np.maximum(e[:, 0] + e[:, 1], 1e-12)
        spec_score = spec_probs[split][mask][:, 1]
        ens_auc = roc_auc_score(y01, ens_score)
        spec_auc = roc_auc_score(y01, spec_score)
        print(f"{split:5s} n={mask.sum():5d}  ensemble AUC={ens_auc:.4f}   specialist AUC={spec_auc:.4f}   "
              f"delta={spec_auc - ens_auc:+.4f}")
        # also the naive 0.5-threshold binary accuracy of each
        ens_acc = accuracy_score(y01, (ens_score > 0.5).astype(int))
        spec_acc = accuracy_score(y01, (spec_score > 0.5).astype(int))
        print(f"       binary acc @0.5: ensemble={ens_acc:.4f}  specialist={spec_acc:.4f}")

    print("\n===== (B) GATED SYSTEM: specialist overrides when ensemble predicts 0 or 1 =====")
    base_pred = {s: np.argmax(ens[s], axis=1) for s in ens}
    for s in ("test", "auto"):
        print(f"{s:5s} baseline {metrics_5class(labels[s], base_pred[s])}")

    print("\nthreshold sweep (specialist P(grade1) > t  =>  predict 1):")
    header = f"{'t':>5s} | {'test acc':>9s} {'test f1':>8s} {'test qwk':>9s} | {'auto acc':>9s} {'auto f1':>8s} {'auto qwk':>9s} | {'test g1 recall':>14s}"
    print(header)
    print("-" * len(header))
    for t in np.arange(0.30, 0.85, 0.05):
        row = {}
        for s in ("test", "auto"):
            pred = base_pred[s].copy()
            gate = pred <= 1
            pred[gate] = (spec_probs[s][gate][:, 1] > t).astype(int)
            row[s] = metrics_5class(labels[s], pred)
            if s == "test":
                cm = confusion_matrix(labels[s], pred, labels=[0, 1, 2, 3, 4])
                g1_recall = cm[1, 1] / cm[1].sum()
        print(f"{t:5.2f} | {row['test']['accuracy']:9.4f} {row['test']['macro_f1']:8.4f} {row['test']['qwk']:9.4f} | "
              f"{row['auto']['accuracy']:9.4f} {row['auto']['macro_f1']:8.4f} {row['auto']['qwk']:9.4f} | {g1_recall:14.4f}")

    log_result({"model": "densenet201_v23_grade01_specialist", "checkpoint": str(CKPT_PATH),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
