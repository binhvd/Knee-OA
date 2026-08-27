"""Round 2 of label cleaning. The first attempt (clean_labels.py) used a
weak auditor (5-fold DenseNet121, only 8+6 epochs, plain Adam) and pruning
its flagged 27% of training images made results *worse* -- plausibly
because the auditor itself wasn't accurate enough to tell real label noise
apart from genuinely-hard-but-correctly-labeled examples. This version uses
the recipe that's actually won every round since (SGD + momentum, light
augmentation, frozen-BN fine-tuning, longer schedule) for the auditor, on
the theory that a better classifier produces a more precise noise audit
(fewer, higher-confidence flags) rather than just a bigger prune list.
"""
import json
import sys
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.model_selection import StratifiedKFold
from cleanlab.filter import find_label_issues

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, NUM_CLASSES
from models import build_transfer_model, unfreeze_for_finetune

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
OUT_PATH = RESULTS_DIR / "cleaned_train_v2.json"

N_FOLDS = 4
AUDITOR_BACKBONE = "densenet201"


def train_fold(train_paths, train_labels, val_paths, epochs_head=10, epochs_ft=20):
    model, base = build_transfer_model(AUDITOR_BACKBONE, augment=True, light_augment=True)
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=64, augment=True, shuffle=True)
    model.fit(train_ds, epochs=epochs_head, verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // 64)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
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
        print(f"\n===== auditor v2 fold {fold+1}/{N_FOLDS} =====")
        probs = train_fold(paths[tr_idx].tolist(), labels[tr_idx].tolist(), paths[va_idx].tolist())
        oof_probs[va_idx] = probs
        fold_acc = (np.argmax(probs, axis=1) == labels[va_idx]).mean()
        print(f"fold {fold+1} OOF accuracy: {fold_acc:.4f}")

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
