"""Round 13: test whether CLAHE-preprocessed images (round-13 data prep)
help, using the exact recipe that's won every architecture round so far
(SGD + light augmentation + ordinal loss, DenseNet201, 224px). Direct
comparison against round 5's identical recipe on unprocessed images
(68.2% acc, QWK 0.842).
"""
import json
import sys
import time
import pathlib

from tensorflow import keras

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import make_dataset_from_paths, class_weights, NUM_CLASSES
from models import build_transfer_model, unfreeze_for_finetune
from train_v2 import predict_tta, metrics_from_probs, BATCH_SIZE
from train_v5 import ordinal_aware_loss

DATA_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "KneeXrayData" / "ClsKLData" / "kneeKL224_clahe"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v13"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v13.jsonl"


def list_split(split):
    paths, labels = [], []
    for c in range(NUM_CLASSES):
        d = DATA_ROOT / split / str(c)
        for p in sorted(d.glob("*.png")):
            paths.append(str(p))
            labels.append(c)
    return paths, labels


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def main(model_name="densenet201", epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")
    print(f"CLAHE train size: {len(train_paths)}")

    print(f"\n===== v13 (CLAHE + SGD + ordinal): {model_name} =====")
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = class_weights(train_labels)
    loss = ordinal_aware_loss(lambda_reg)

    model, base = build_transfer_model(model_name, augment=True, light_augment=True)
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"{model_name}_clahe.keras"
    model.save(ckpt_path)

    test_probs = predict_tta(model, test_paths)
    auto_probs = predict_tta(model, auto_paths)
    test_m = metrics_from_probs(test_labels, test_probs)
    auto_m = metrics_from_probs(auto_labels, auto_probs)
    print(f"--- {model_name}_v13_clahe test(TTA) --- {test_m}")
    print(f"--- {model_name}_v13_clahe auto_test(TTA) --- {auto_m}")
    log_result({"model": f"{model_name}_v13_clahe", "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m,
                "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
