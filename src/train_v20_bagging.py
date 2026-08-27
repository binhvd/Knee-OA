"""Round 20: 5-seed bagging of round 9's exact recipe (DenseNet201, 299px,
SGD + light augmentation + ordinal loss + frozen-BN fine-tune) for variance
reduction. Round 9 was a single training run -- a full retrain draws a
different random weight init and augmentation stochasticity every time, so
some of its 69.9% acc / 0.844 QWK is just this-particular-run luck. This
trains the identical recipe 5x from different global seeds and averages the
5 models' TTA probabilities. This is "bagging" in the multiple-independent-
seeds sense, not bootstrap-resampled-data: the training set here is already
small (~5.8k images) and class-imbalanced, so resampling it with replacement
would shrink each run's effective class coverage rather than reduce
variance, whereas keeping the full set and varying only the random seed
isolates exactly the noise source we want to average out.

Note: round 9's data pipeline shuffles with a hardcoded seed=42, so the
epoch-order-within-training differs run to run (reshuffle_each_iteration),
but the *starting* shuffle state is shared across seeds; the randomness that
actually varies here is weight initialization and augmentation sampling
(flip/rotation/brightness/contrast/crop), both driven by the global seed we
set per run.
"""
import json
import pathlib
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v20"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v20.jsonl"

SEEDS = [0, 1, 2, 3, 4]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_one_seed(seed, train_paths, train_labels, val_paths, val_labels,
                    epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    keras.utils.set_random_seed(seed)
    print(f"\n===== v20 seed={seed}: densenet201 299px bagging member =====")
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

    ckpt_path = CKPT_DIR / f"densenet201_299px_seed{seed}.keras"
    model.save(ckpt_path)
    return ckpt_path, train_time


def main():
    train_paths, train_labels = train_v9.list_split("train")
    val_paths, val_labels = train_v9.list_split("val")
    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    all_test_probs = []
    all_auto_probs = []
    for seed in SEEDS:
        ckpt_path, train_time = train_one_seed(seed, train_paths, train_labels, val_paths, val_labels)
        model = keras.models.load_model(
            ckpt_path, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        test_probs = train_v9.predict_tta(model, test_paths)
        auto_probs = train_v9.predict_tta(model, auto_paths)
        test_m = metrics_from_probs(test_labels, test_probs)
        auto_m = metrics_from_probs(auto_labels, auto_probs)
        print(f"--- seed={seed} test(TTA) --- {test_m}")
        print(f"--- seed={seed} auto_test(TTA) --- {auto_m}")
        log_result({"model": f"densenet201_v20_seed{seed}", "train_time_sec": round(train_time, 1),
                    "test_tta": test_m, "auto_test_tta": auto_m, "checkpoint": str(ckpt_path),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        all_test_probs.append(test_probs)
        all_auto_probs.append(auto_probs)
        keras.backend.clear_session()

    bag_test = np.mean(all_test_probs, axis=0)
    bag_auto = np.mean(all_auto_probs, axis=0)
    bag_test_m = metrics_from_probs(test_labels, bag_test)
    bag_auto_m = metrics_from_probs(auto_labels, bag_auto)
    print("\n===== 5-SEED BAG (densenet201 299px) =====")
    print(f"test: {bag_test_m}")
    print(f"auto_test: {bag_auto_m}")
    log_result({"model": "densenet201_v20_5seed_bag", "test_tta": bag_test_m, "auto_test_tta": bag_auto_m})

    test_accs = [metrics_from_probs(test_labels, p)["accuracy"] for p in all_test_probs]
    auto_accs = [metrics_from_probs(auto_labels, p)["accuracy"] for p in all_auto_probs]
    print(f"\nper-seed test acc: {[round(a, 4) for a in test_accs]}  mean={np.mean(test_accs):.4f}  std={np.std(test_accs):.4f}")
    print(f"per-seed auto acc: {[round(a, 4) for a in auto_accs]}  mean={np.mean(auto_accs):.4f}  std={np.std(auto_accs):.4f}")
    print(f"bag test acc: {bag_test_m['accuracy']:.4f}  (vs per-seed mean {np.mean(test_accs):.4f})")
    print(f"bag auto acc: {bag_auto_m['accuracy']:.4f}  (vs per-seed mean {np.mean(auto_accs):.4f})")


if __name__ == "__main__":
    main()
