"""Generate out-of-fold predicted probabilities on the training set with a
fast auditor model, then run Cleanlab to flag likely-mislabeled images.
KL grading has well-documented inter-rater disagreement, and prior work on
this exact dataset (EfficientNetB5 + Cleanlab) found this step worth ~12pp
of test accuracy. We only touch the train split; val/test/auto_test remain
untouched ground truth for honest evaluation.
"""
import json
import sys
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import StratifiedKFold
from cleanlab.filter import find_label_issues

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, NUM_CLASSES
from models import build_transfer_model, unfreeze_for_finetune

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
OUT_PATH = RESULTS_DIR / "cleaned_train.json"

N_FOLDS = 5
AUDITOR_BACKBONE = "densenet121"


def train_fold(train_paths, train_labels, val_paths, epochs_head=8, epochs_ft=6):
    model, base = build_transfer_model(AUDITOR_BACKBONE, augment=True)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=64, augment=True, shuffle=True)
    model.fit(train_ds, epochs=epochs_head, verbose=2)

    unfreeze_for_finetune(base)
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, epochs=epochs_ft, verbose=2)

    val_ds = make_dataset_from_paths(val_paths, [0] * len(val_paths), batch_size=64)
    probs = model.predict(val_ds, verbose=0)
    keras.backend.clear_session()
    return probs


def main():
    paths, labels = list_split("train")
    paths = np.array(paths)
    labels = np.array(labels)
    oof_probs = np.zeros((len(paths), NUM_CLASSES), dtype=np.float32)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(paths, labels)):
        print(f"\n===== auditor fold {fold+1}/{N_FOLDS} =====")
        probs = train_fold(paths[tr_idx].tolist(), labels[tr_idx].tolist(), paths[va_idx].tolist())
        oof_probs[va_idx] = probs

    issue_idx = find_label_issues(
        labels=labels,
        pred_probs=oof_probs,
        return_indices_ranked_by="self_confidence",
    )
    print(f"\nFlagged {len(issue_idx)} / {len(paths)} training images as likely mislabeled "
          f"({100*len(issue_idx)/len(paths):.1f}%)")

    issue_set = set(issue_idx.tolist())
    kept = [{"path": p, "label": int(l)} for i, (p, l) in enumerate(zip(paths, labels)) if i not in issue_set]
    removed = [{"path": p, "label": int(l), "pred_probs": oof_probs[i].tolist()}
               for i, (p, l) in enumerate(zip(paths, labels)) if i in issue_set]

    OUT_PATH.write_text(json.dumps({"kept": kept, "removed": removed}, indent=2))
    print(f"Kept {len(kept)} images, wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
