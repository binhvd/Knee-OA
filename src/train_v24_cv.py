"""Round 24: 5-fold cross-validation ensemble of round 9's recipe.

This is the direct counterpart to round 20's 5-seed bag, and the comparison
is the point. Round 20 trained the same recipe 5x on the SAME data with
different seeds; the members' errors stayed highly correlated, so the bag
did not help the round-11 ensemble (swapping it in actually cost 0.7pp
accuracy). Here the 5 members instead each train on a different 4/5 of the
data, so their errors have a structural reason to decorrelate rather than
just a stochastic one. If data-decorrelation also fails to beat the single
round-9 checkpoint, that is strong evidence the ensemble is saturated.

Folds are stratified over the pooled train+val images (6,604 total), since
val is otherwise only used for early stopping; each fold model early-stops
on its own held-out fifth, so no model ever sees its own validation data.
test and auto_test remain untouched holdouts throughout.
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
CKPT_DIR = RESULTS_DIR / "checkpoints_v24"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v24.jsonl"
PROBS_PATH = RESULTS_DIR / "cv_ensemble_probs.npz"

N_FOLDS = 5


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_fold(fold, train_paths, train_labels, val_paths, val_labels,
               epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    keras.utils.set_random_seed(100 + fold)
    print(f"\n===== v24 fold {fold}: train={len(train_paths)} val={len(val_paths)} =====")
    train_ds = train_v9.make_dataset(train_paths, train_labels, augment=True, shuffle=True)
    val_ds = train_v9.make_dataset(val_paths, val_labels)
    cw = train_v9.class_weights(train_labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model, base = train_v9.build_model("densenet201")
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // train_v9.BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"densenet201_299px_fold{fold}.keras"
    model.save(ckpt_path)
    return ckpt_path, train_time


def main():
    tr_paths, tr_labels = train_v9.list_split("train")
    va_paths, va_labels = train_v9.list_split("val")
    all_paths = np.array(tr_paths + va_paths)
    all_labels = np.array(tr_labels + va_labels)
    print(f"pooled train+val: {len(all_paths)} images")

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_test_probs, fold_auto_probs = [], []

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
        test_probs = train_v9.predict_tta(model, test_paths)
        auto_probs = train_v9.predict_tta(model, auto_paths)
        test_m = metrics_from_probs(test_labels, test_probs)
        auto_m = metrics_from_probs(auto_labels, auto_probs)
        print(f"--- fold {fold} test(TTA) --- {test_m}")
        print(f"--- fold {fold} auto_test(TTA) --- {auto_m}")
        log_result({"model": f"densenet201_v24_fold{fold}", "train_time_sec": round(train_time, 1),
                    "test_tta": test_m, "auto_test_tta": auto_m, "checkpoint": str(ckpt_path),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        fold_test_probs.append(test_probs)
        fold_auto_probs.append(auto_probs)
        keras.backend.clear_session()

    cv_test = np.mean(fold_test_probs, axis=0)
    cv_auto = np.mean(fold_auto_probs, axis=0)
    cv_test_m = metrics_from_probs(test_labels, cv_test)
    cv_auto_m = metrics_from_probs(auto_labels, cv_auto)
    print("\n===== 5-FOLD CV ENSEMBLE =====")
    print(f"test: {cv_test_m}")
    print(f"auto_test: {cv_auto_m}")
    log_result({"model": "densenet201_v24_5fold_cv_ensemble", "test_tta": cv_test_m, "auto_test_tta": cv_auto_m})

    np.savez(PROBS_PATH, test=cv_test, auto=cv_auto)
    print(f"saved CV ensemble probabilities to {PROBS_PATH}")

    test_accs = [metrics_from_probs(test_labels, p)["accuracy"] for p in fold_test_probs]
    auto_accs = [metrics_from_probs(auto_labels, p)["accuracy"] for p in fold_auto_probs]
    print(f"\nper-fold test acc: {[round(a, 4) for a in test_accs]}  mean={np.mean(test_accs):.4f}  std={np.std(test_accs):.4f}")
    print(f"per-fold auto acc: {[round(a, 4) for a in auto_accs]}  mean={np.mean(auto_accs):.4f}  std={np.std(auto_accs):.4f}")
    print(f"CV-ensemble gain over per-fold mean: test {cv_test_m['accuracy'] - np.mean(test_accs):+.4f}  "
          f"auto {cv_auto_m['accuracy'] - np.mean(auto_accs):+.4f}")

    print("\nreference points:")
    print("  round 9  single checkpoint : test acc 0.6987  auto 0.6992  (test qwk 0.8444)")
    print("  round 20 5-seed bag        : test acc 0.7017  auto 0.6953  (test qwk 0.8557)")


if __name__ == "__main__":
    main()
