import json
import sys
import time
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, class_weights, NUM_CLASSES
from models import build_transfer_model, unfreeze_for_finetune

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v2"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v2.jsonl"
CLEANED_PATH = RESULTS_DIR / "cleaned_train.json"

BATCH_SIZE = 64
CANDIDATES = ["convnexttiny", "densenet121", "densenet169", "efficientnetb3"]


def load_cleaned_train():
    data = json.loads(CLEANED_PATH.read_text())
    kept = data["kept"]
    paths = [d["path"] for d in kept]
    labels = [d["label"] for d in kept]
    return paths, labels


def predict_tta(model, paths, batch_size=64):
    ds_plain = make_dataset_from_paths(paths, [0] * len(paths), batch_size=batch_size)
    probs_plain = model.predict(ds_plain, verbose=0)

    ds_flip = make_dataset_from_paths(paths, [0] * len(paths), batch_size=batch_size)
    ds_flip = ds_flip.map(lambda x, y: (tf.image.flip_left_right(x), y))
    probs_flip = model.predict(ds_flip, verbose=0)

    return (probs_plain + probs_flip) / 2.0


def metrics_from_probs(y_true, probs):
    y_pred = np.argmax(probs, axis=1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_one(model_name, train_paths, train_labels, val_paths, val_labels,
              epochs_head=15, epochs_ft=30):
    print(f"\n===== v2: {model_name} =====")
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = class_weights(train_labels)

    loss = "sparse_categorical_crossentropy"
    model, base = build_transfer_model(model_name, augment=True)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-5, epochs_ft * steps_per_epoch, alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(lr_schedule), loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"{model_name}.keras"
    model.save(ckpt_path)
    keras.backend.clear_session()
    return ckpt_path, train_time


def main():
    train_paths, train_labels = load_cleaned_train()
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_test_paths, auto_test_labels = list_split("auto_test")
    print(f"cleaned train size: {len(train_paths)} (originally 5778)")

    all_probs_test = {}
    all_probs_auto = {}
    for name in CANDIDATES:
        try:
            ckpt_path, train_time = train_one(name, train_paths, train_labels, val_paths, val_labels)
            model = keras.models.load_model(ckpt_path)

            test_probs = predict_tta(model, test_paths)
            auto_probs = predict_tta(model, auto_test_paths)
            all_probs_test[name] = test_probs
            all_probs_auto[name] = auto_probs

            test_m = metrics_from_probs(test_labels, test_probs)
            auto_m = metrics_from_probs(auto_test_labels, auto_probs)
            print(f"--- {name} test(TTA) --- {test_m}")
            print(f"--- {name} auto_test(TTA) --- {auto_m}")
            log_result({
                "model": name, "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m,
                "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            keras.backend.clear_session()
        except Exception as e:
            print(f"FAILED {name}: {e}")
            log_result({"model": name, "error": str(e), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    if len(all_probs_test) >= 2:
        ens_test = np.mean(list(all_probs_test.values()), axis=0)
        ens_auto = np.mean(list(all_probs_auto.values()), axis=0)
        ens_test_m = metrics_from_probs(test_labels, ens_test)
        ens_auto_m = metrics_from_probs(auto_test_labels, ens_auto)
        print(f"\n===== ENSEMBLE ({'+'.join(all_probs_test.keys())}) =====")
        print(f"test(TTA+ensemble): {ens_test_m}")
        print(f"auto_test(TTA+ensemble): {ens_auto_m}")
        log_result({
            "model": "ensemble_" + "+".join(all_probs_test.keys()),
            "test_tta": ens_test_m, "auto_test_tta": ens_auto_m,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    print("\n\n===== SUMMARY v2 (sorted by test accuracy) =====")
    records = [json.loads(l) for l in open(RESULTS_PATH) if json.loads(l).get("test_tta")]
    records.sort(key=lambda r: r["test_tta"]["accuracy"], reverse=True)
    for r in records:
        t = r["test_tta"]
        print(f"{r['model']:35s} acc={t['accuracy']:.4f} f1={t['macro_f1']:.4f} qwk={t['qwk']:.4f}")


if __name__ == "__main__":
    main()
