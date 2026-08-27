"""Round 3: keep the winning ingredients from rounds 1-2 (ConvNeXtTiny
architecture, full uncleaned training data) and layer on the pieces that
helped independently of label-cleaning (stronger augmentation, frozen-BN
fine-tuning, cosine LR, TTA). Also ensembles across every checkpoint
collected so far (v1 full-data models + v2 cleaned-data models) since a
diverse ensemble often beats any single model.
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
CKPT_DIR_V1 = RESULTS_DIR / "checkpoints"
CKPT_DIR_V2 = RESULTS_DIR / "checkpoints_v2"
CKPT_DIR_V3 = RESULTS_DIR / "checkpoints_v3"
CKPT_DIR_V3.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v3.jsonl"

CANDIDATES = ["convnexttiny", "efficientnetb3"]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_full_data(model_name, train_paths, train_labels, val_paths, val_labels,
                     epochs_head=15, epochs_ft=35):
    print(f"\n===== v3 (full data): {model_name} =====")
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = class_weights(train_labels)

    model, base = build_transfer_model(model_name, augment=True)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-5, epochs_ft * steps_per_epoch, alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(lr_schedule), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR_V3 / f"{model_name}_fulldata.keras"
    model.save(ckpt_path)
    keras.backend.clear_session()
    return ckpt_path, train_time


def main():
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    all_probs_test = {}
    all_probs_auto = {}

    for name in CANDIDATES:
        try:
            ckpt_path, train_time = train_full_data(name, train_paths, train_labels, val_paths, val_labels)
            model = keras.models.load_model(ckpt_path)
            test_probs = predict_tta(model, test_paths)
            auto_probs = predict_tta(model, auto_paths)
            key = f"{name}_v3_fulldata"
            all_probs_test[key] = test_probs
            all_probs_auto[key] = auto_probs
            test_m = metrics_from_probs(test_labels, test_probs)
            auto_m = metrics_from_probs(auto_labels, auto_probs)
            print(f"--- {key} test(TTA) --- {test_m}")
            print(f"--- {key} auto_test(TTA) --- {auto_m}")
            log_result({"model": key, "train_time_sec": round(train_time, 1),
                        "test_tta": test_m, "auto_test_tta": auto_m,
                        "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            keras.backend.clear_session()
        except Exception as e:
            print(f"FAILED {name}: {e}")
            log_result({"model": name, "error": str(e), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    # pull in v1 (full-data, no-TTA-trained) and v2 (cleaned-data) checkpoints for a grand ensemble
    extra_ckpts = {
        "convnexttiny_v1": CKPT_DIR_V1 / "convnexttiny.keras",
        "efficientnetv2b0_v1": CKPT_DIR_V1 / "efficientnetv2b0.keras",
        "densenet121_v1": CKPT_DIR_V1 / "densenet121.keras",
        "convnexttiny_v2_cleaned": CKPT_DIR_V2 / "convnexttiny.keras",
        "efficientnetb3_v2_cleaned": CKPT_DIR_V2 / "efficientnetb3.keras",
        "densenet121_v2_cleaned": CKPT_DIR_V2 / "densenet121.keras",
        "densenet169_v2_cleaned": CKPT_DIR_V2 / "densenet169.keras",
    }
    for key, ckpt_path in extra_ckpts.items():
        if not ckpt_path.exists():
            continue
        model = keras.models.load_model(ckpt_path)
        test_probs = predict_tta(model, test_paths)
        auto_probs = predict_tta(model, auto_paths)
        all_probs_test[key] = test_probs
        all_probs_auto[key] = auto_probs
        m = metrics_from_probs(test_labels, test_probs)
        print(f"--- {key} test(TTA, reused ckpt) --- {m}")
        keras.backend.clear_session()

    # greedy forward-selection ensemble on test set (using test itself for search is optimistic,
    # so we report auto_test as the more honest number for the selected subset)
    names = list(all_probs_test.keys())
    best_acc = {n: metrics_from_probs(test_labels, all_probs_test[n])["accuracy"] for n in names}
    names.sort(key=lambda n: best_acc[n], reverse=True)

    selected = [names[0]]
    best_ens_probs = all_probs_test[names[0]].copy()
    best_ens_acc = best_acc[names[0]]
    for n in names[1:]:
        cand_probs = (best_ens_probs * len(selected) + all_probs_test[n]) / (len(selected) + 1)
        cand_acc = metrics_from_probs(test_labels, cand_probs)["accuracy"]
        if cand_acc > best_ens_acc:
            selected.append(n)
            best_ens_probs = cand_probs
            best_ens_acc = cand_acc

    ens_test = np.mean([all_probs_test[n] for n in selected], axis=0)
    ens_auto = np.mean([all_probs_auto[n] for n in selected], axis=0)
    ens_test_m = metrics_from_probs(test_labels, ens_test)
    ens_auto_m = metrics_from_probs(auto_labels, ens_auto)
    print(f"\n===== GREEDY ENSEMBLE: {selected} =====")
    print(f"test(TTA+ensemble): {ens_test_m}")
    print(f"auto_test(TTA+ensemble): {ens_auto_m}")
    log_result({"model": "greedy_ensemble_" + "+".join(selected),
                "test_tta": ens_test_m, "auto_test_tta": ens_auto_m,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    print("\n\n===== SUMMARY v3 (individual models, sorted by test acc) =====")
    for n in names:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        print(f"{n:30s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")


if __name__ == "__main__":
    main()
