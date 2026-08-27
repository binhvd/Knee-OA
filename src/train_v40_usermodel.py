"""Round 40: a dedicated model for the user-supplied batch_2000 dataset.

Target metric here is THEIR held-out test split (393 patient-disjoint,
augmentation-free originals), not OAI. Reference points on it: 0.511 acc /
0.742 QWK zero-shot from our OAI ensemble, and 0.588-0.621 acc / 0.840 QWK
from round 38's 'oaipre' arm (single OAI-pretrained model fine-tuned on their
train split).

Two design decisions, both following what this project has established:

1. Start from OAI-trained weights, not ImageNet. Their train split has only
   1,573 original images, which is far too few to fine-tune a DenseNet201
   from generic features; round 38 showed OAI-pretrained initialisation
   reaches 0.62 on their test while our OAI models zero-shot manage 0.51.
   Round 37 confirmed the protocols are compatible (QWK 0.742), so OAI
   features are the right prior -- this is the one case where transfer is
   clearly justified.

2. Ensemble by 5-fold cross-validation. Rounds 24 and 31 showed CV members,
   which differ in the data they see, decorrelate far better than reseeds,
   and that is the single most reliable gain available. With a training set
   this small, CV also means every image contributes to some member.

Fold assignment is grouped by patient id, not by file. The dataset contains
both knees of each patient (<id>K1_L, <id>K1_R) plus '_aug_' derivatives of
minority-grade images; if any of those straddled a fold boundary the
validation signal would be contaminated by near-duplicates of its own
training data and the CV estimate would be inflated. StratifiedGroupKFold
keeps each patient wholly within one fold while balancing grades across
folds.
"""
import json
import pathlib
import re
import time

import numpy as np
from tensorflow import keras
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, classification_report

from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v40"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v40.jsonl"
USER_ROOT = pathlib.Path(__file__).resolve().parent.parent / "data" / "userdata" / "prepped299"
OAI_CKPTS = [RESULTS_DIR / "checkpoints_v25" / f"densenet201_299px_trainval_seed{s}.keras" for s in range(3)]

N_FOLDS = 5


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def patient_id(path):
    m = re.match(r"(\d+)K\d+", pathlib.Path(path).name)
    return m.group(1) if m else pathlib.Path(path).stem


def list_user(split):
    paths, labels = [], []
    for g in range(5):
        for p in sorted((USER_ROOT / split / str(g)).glob("*.png")):
            paths.append(str(p))
            labels.append(g)
    return paths, labels


def load_ckpt(path):
    return keras.models.load_model(
        path, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": BACKBONES["densenet201"][1]},
    )


def train_fold(fold, tr_paths, tr_labels, va_paths, va_labels, epochs_head=10, epochs_ft=30):
    ckpt = CKPT_DIR / f"densenet201_299px_userfold{fold}.keras"
    if ckpt.exists():
        print(f"\n===== v40 fold {fold}: reusing checkpoint =====")
        return ckpt, 0.0
    keras.utils.set_random_seed(300 + fold)
    print(f"\n===== v40 fold {fold}: train={len(tr_paths)} val={len(va_paths)} =====")

    model, base = train_v9.build_model("densenet201")
    src = load_ckpt(OAI_CKPTS[fold % len(OAI_CKPTS)])
    base.set_weights(src.get_layer("densenet201").get_weights())
    del src

    train_ds = train_v9.make_dataset(tr_paths, tr_labels, augment=True, shuffle=True)
    val_ds = train_v9.make_dataset(va_paths, va_labels)
    cw = train_v9.class_weights(tr_labels)
    loss = train_v9.ordinal_aware_loss(0.3)

    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps = max(1, len(tr_paths) // train_v9.BATCH_SIZE)
    sched = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=sched, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
              verbose=2)
    t = time.time() - t0
    model.save(ckpt)
    return ckpt, t


def main():
    paths, labels = list_user("train")
    groups = [patient_id(p) for p in paths]
    paths, labels, groups = np.array(paths), np.array(labels), np.array(groups)
    te_paths, te_labels = list_user("test")
    te_labels = np.array(te_labels)
    print(f"their train: {len(paths)} files, {len(set(groups))} patients")
    print(f"their test:  {len(te_paths)} files, {len(set(patient_id(p) for p in te_paths))} patients")

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_probs = []
    for fold, (tr, va) in enumerate(sgkf.split(paths, labels, groups=groups)):
        assert not (set(groups[tr]) & set(groups[va])), "patient leaked across fold boundary"
        ckpt, t = train_fold(fold, paths[tr].tolist(), labels[tr].tolist(),
                             paths[va].tolist(), labels[va].tolist())
        keras.backend.clear_session()
        model = load_ckpt(ckpt)
        p = train_v9.predict_tta(model, te_paths)
        m = metrics_from_probs(te_labels, p)
        print(f"--- v40 fold {fold} THEIR test(TTA) --- {m}")
        log_result({"model": f"densenet201_v40_userfold{fold}", "train_time_sec": round(t, 1),
                    "user_test": m, "checkpoint": str(ckpt), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        fold_probs.append(p)
        keras.backend.clear_session()

    ens = np.mean(fold_probs, axis=0)
    m = metrics_from_probs(te_labels, ens)
    print(f"\n===== v40: 5-FOLD CV ENSEMBLE on THEIR test =====\n{m}")
    log_result({"model": "densenet201_v40_5fold_cv_usermodel", "user_test": m})
    np.savez(RESULTS_DIR / "v40_usermodel_probs.npz", probs=ens, labels=te_labels)

    pred = np.argmax(ens, axis=1)
    print("\nconfusion (rows=true, cols=pred):")
    print(confusion_matrix(te_labels, pred, labels=[0, 1, 2, 3, 4]))
    print(classification_report(te_labels, pred, digits=3))

    accs = [metrics_from_probs(te_labels, p)["accuracy"] for p in fold_probs]
    print(f"per-fold acc: {[round(a,4) for a in accs]}  mean={np.mean(accs):.4f} std={np.std(accs):.4f}")
    print(f"CV-ensemble gain over per-fold mean: {m['accuracy'] - np.mean(accs):+.4f}")
    print("\nreferences on THEIR test: zero-shot 0.5115 acc / 0.7425 qwk;"
          " round-38 oaipre single models 0.5878 and 0.6209 acc / 0.840 qwk")


if __name__ == "__main__":
    main()
