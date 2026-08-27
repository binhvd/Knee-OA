"""Round 32: 5-fold CV (round 24's structure) with class weighting OFF
(round 29's finding). These are the two best levers found so far and they
have never been combined, which is worth doing because they are orthogonal:
round 24 changes what data each member sees, round 29 changes the training
objective. Round 24 gave the best-balanced ensemble; round 29 showed that
dropping inverse-frequency class weighting is worth about +1.0pp test /
+1.75pp auto accuracy on our own data.

The expected tension is macro F1: class weighting off buys accuracy by
favouring majority grades (round 29's macro F1 fell to 0.695 from 0.736),
while CV ensembling has consistently *raised* macro F1 (round 24 reached
0.725). Whether the combination keeps the accuracy gain without giving back
the F1 is exactly what this measures.

Identical to train_v24_cv.py apart from class_weight, so the comparison is
clean.
"""
import json
import pathlib
import time

import numpy as np
from tensorflow import keras
from sklearn.model_selection import StratifiedKFold

from models import unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v32"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v32.jsonl"
PROBS_PATH = RESULTS_DIR / "v32_cv_nocw_probs.npz"

N_FOLDS = 5


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_fold(fold, train_paths, train_labels, val_paths, val_labels,
               epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    keras.utils.set_random_seed(200 + fold)
    print(f"\n===== v32 fold {fold} (no class weighting): train={len(train_paths)} val={len(val_paths)} =====")
    train_ds = train_v9.make_dataset(train_paths, train_labels, augment=True, shuffle=True)
    val_ds = train_v9.make_dataset(val_paths, val_labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model, base = train_v9.build_model("densenet201")
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // train_v9.BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"densenet201_299px_nocw_fold{fold}.keras"
    model.save(ckpt_path)
    return ckpt_path, train_time


def main():
    tr_paths, tr_labels = train_v9.list_split("train")
    va_paths, va_labels = train_v9.list_split("val")
    all_paths = np.array(tr_paths + va_paths)
    all_labels = np.array(tr_labels + va_labels)

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_test, fold_auto = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(all_paths, all_labels)):
        ckpt_path, train_time = train_fold(
            fold,
            all_paths[tr_idx].tolist(), all_labels[tr_idx].tolist(),
            all_paths[va_idx].tolist(), all_labels[va_idx].tolist(),
        )
        model = keras.models.load_model(
            ckpt_path, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        tp = train_v9.predict_tta(model, test_paths)
        ap = train_v9.predict_tta(model, auto_paths)
        tm = metrics_from_probs(test_labels, tp)
        am = metrics_from_probs(auto_labels, ap)
        print(f"--- v32 fold {fold} test(TTA) --- {tm}")
        print(f"--- v32 fold {fold} auto_test(TTA) --- {am}")
        log_result({"model": f"densenet201_v32_nocw_fold{fold}", "train_time_sec": round(train_time, 1),
                    "test_tta": tm, "auto_test_tta": am, "checkpoint": str(ckpt_path),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        fold_test.append(tp)
        fold_auto.append(ap)
        keras.backend.clear_session()

    cv_test = np.mean(fold_test, axis=0)
    cv_auto = np.mean(fold_auto, axis=0)
    tm = metrics_from_probs(test_labels, cv_test)
    am = metrics_from_probs(auto_labels, cv_auto)
    print("\n===== v32: 5-FOLD CV, NO CLASS WEIGHTING =====")
    print(f"test: {tm}")
    print(f"auto_test: {am}")
    log_result({"model": "densenet201_v32_5fold_cv_nocw", "test_tta": tm, "auto_test_tta": am})
    np.savez(PROBS_PATH, test=cv_test, auto=cv_auto)

    accs = [metrics_from_probs(test_labels, p)["accuracy"] for p in fold_test]
    print(f"\nper-fold test acc: {[round(a,4) for a in accs]}  mean={np.mean(accs):.4f} std={np.std(accs):.4f}")
    print("\nreferences:")
    print("  round 24 (CV, class weighting ON) : test 0.7144 f1 0.7253 qwk 0.8580 | auto 0.7136 f1 0.7238 qwk 0.8588")
    print("  round 29 (no CV, weighting OFF)   : test 0.7198 f1 0.6949 qwk 0.8533 | auto 0.7156 f1 0.6953 qwk 0.8494")
    print("  round 31 (4-family ensemble)      : test 0.7264 f1 0.7201 qwk 0.8621 | auto 0.7156 f1 0.7167 qwk 0.8575")


if __name__ == "__main__":
    main()
