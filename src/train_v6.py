"""Round 6: a real hybrid model — fuse pooled embeddings from DenseNet201
(our best single backbone, 69% acc) and ConvNeXtTiny (architecturally very
different: ConvNeXt uses LayerNorm + large-kernel depthwise convs vs
DenseNet's dense BatchNorm blocks) into one classification head, trained
end-to-end with the winning recipe (SGD + light augmentation) and the
ordinal-aware loss from round 5.
"""
import json
import sys
import time
import pathlib

from tensorflow import keras

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, class_weights
from models import build_hybrid_model, unfreeze_for_finetune
from train_v2 import predict_tta, metrics_from_probs, BATCH_SIZE
from train_v5 import ordinal_aware_loss

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v6"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v6.jsonl"

BACKBONE_SET = ["densenet201", "convnexttiny"]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def main(epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    name = "hybrid_" + "+".join(BACKBONE_SET)
    print(f"\n===== v6 (hybrid): {name} =====")
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = class_weights(train_labels)
    loss = ordinal_aware_loss(lambda_reg)

    model, bases = build_hybrid_model(BACKBONE_SET, light_augment=True)
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
              verbose=2)

    for base in bases:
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

    ckpt_path = CKPT_DIR / f"{name}.keras"
    model.save(ckpt_path)

    test_probs = predict_tta(model, test_paths)
    auto_probs = predict_tta(model, auto_paths)
    test_m = metrics_from_probs(test_labels, test_probs)
    auto_m = metrics_from_probs(auto_labels, auto_probs)
    print(f"--- {name} test(TTA) --- {test_m}")
    print(f"--- {name} auto_test(TTA) --- {auto_m}")
    log_result({"model": name, "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m,
                "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
