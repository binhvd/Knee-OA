"""Round 4: the dataset ships reference checkpoints named e.g.
'densenet-121-SGD-0', confirming the original authors fine-tuned with SGD+
momentum, not Adam. Also switch to light augmentation (flip + small rotation
only) since KL grading depends on precisely-located joint-space/osteophyte
detail that aggressive zoom/translation can crop out of frame. Full
(uncleaned) training data, since round 2 showed label-pruning hurts more
than it helps here.
"""
import json
import sys
import time
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, class_weights
from models import build_transfer_model, unfreeze_for_finetune
from train_v2 import predict_tta, metrics_from_probs, BATCH_SIZE

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v4"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v4.jsonl"

CANDIDATES = ["convnexttiny", "efficientnetb3", "densenet201"]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_sgd(model_name, train_paths, train_labels, val_paths, val_labels,
              epochs_head=15, epochs_ft=45):
    print(f"\n===== v4 (SGD, light-aug, full data): {model_name} =====")
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = class_weights(train_labels)

    model, base = build_transfer_model(model_name, augment=True, light_augment=True)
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

    ckpt_path = CKPT_DIR / f"{model_name}_sgd.keras"
    model.save(ckpt_path)
    keras.backend.clear_session()
    return ckpt_path, train_time


def main():
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    for name in CANDIDATES:
        try:
            ckpt_path, train_time = train_sgd(name, train_paths, train_labels, val_paths, val_labels)
            model = keras.models.load_model(ckpt_path)
            test_probs = predict_tta(model, test_paths)
            auto_probs = predict_tta(model, auto_paths)
            test_m = metrics_from_probs(test_labels, test_probs)
            auto_m = metrics_from_probs(auto_labels, auto_probs)
            print(f"--- {name}_v4_sgd test(TTA) --- {test_m}")
            print(f"--- {name}_v4_sgd auto_test(TTA) --- {auto_m}")
            log_result({"model": f"{name}_v4_sgd", "train_time_sec": round(train_time, 1),
                        "test_tta": test_m, "auto_test_tta": auto_m,
                        "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            keras.backend.clear_session()
        except Exception as e:
            print(f"FAILED {name}: {e}")
            log_result({"model": name, "error": str(e), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    print("\n\n===== SUMMARY v4 =====")
    records = [json.loads(l) for l in open(RESULTS_PATH) if json.loads(l).get("test_tta")]
    records.sort(key=lambda r: r["test_tta"]["accuracy"], reverse=True)
    for r in records:
        t = r["test_tta"]
        print(f"{r['model']:25s} acc={t['accuracy']:.4f} f1={t['macro_f1']:.4f} qwk={t['qwk']:.4f}")


if __name__ == "__main__":
    main()
