import json
import sys
import time
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import make_dataset, class_weights, NUM_CLASSES
from models import build_transfer_model, build_scratch_cnn, BACKBONES

RESULTS_PATH = pathlib.Path(__file__).resolve().parent.parent / "results" / "results.jsonl"
CKPT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 64


def evaluate(model, ds, name):
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(np.argmax(p, axis=1).tolist())
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    report = classification_report(y_true, y_pred, digits=3)
    print(f"--- {name} ---\nacc={acc:.4f} macro_f1={macro_f1:.4f} qwk={qwk:.4f}\n{report}")
    return {"accuracy": acc, "macro_f1": macro_f1, "qwk": qwk}


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_one(model_name, epochs_head=10, epochs_finetune=15):
    print(f"\n===== {model_name} =====")
    train_ds = make_dataset("train", batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset("val", batch_size=BATCH_SIZE)
    test_ds = make_dataset("test", batch_size=BATCH_SIZE)
    cw = class_weights()

    if model_name == "scratch_cnn":
        model, base = build_scratch_cnn()
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cbs = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        ]
        t0 = time.time()
        model.fit(train_ds, validation_data=val_ds, epochs=40, class_weight=cw, callbacks=cbs, verbose=2)
        train_time = time.time() - t0
    else:
        model, base = build_transfer_model(model_name)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cbs_head = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
        t0 = time.time()
        model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw, callbacks=cbs_head, verbose=2)

        base.trainable = True
        model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cbs_ft = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ]
        model.fit(train_ds, validation_data=val_ds, epochs=epochs_finetune, class_weight=cw, callbacks=cbs_ft, verbose=2)
        train_time = time.time() - t0

    val_metrics = evaluate(model, val_ds, f"{model_name} val")
    test_metrics = evaluate(model, test_ds, f"{model_name} test")

    ckpt_path = CKPT_DIR / f"{model_name}.keras"
    model.save(ckpt_path)

    record = {
        "model": model_name,
        "train_time_sec": round(train_time, 1),
        "val": val_metrics,
        "test": test_metrics,
        "checkpoint": str(ckpt_path),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    log_result(record)
    keras.backend.clear_session()
    return record


if __name__ == "__main__":
    models_to_run = sys.argv[1:] or (["scratch_cnn"] + list(BACKBONES.keys()))
    results = []
    for m in models_to_run:
        try:
            results.append(train_one(m))
        except Exception as e:
            print(f"FAILED {m}: {e}")
            log_result({"model": m, "error": str(e), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    print("\n\n===== SUMMARY (sorted by test QWK) =====")
    results.sort(key=lambda r: r["test"]["qwk"], reverse=True)
    for r in results:
        print(f"{r['model']:20s} test_acc={r['test']['accuracy']:.4f} test_f1={r['test']['macro_f1']:.4f} test_qwk={r['test']['qwk']:.4f}")
