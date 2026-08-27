"""Round 25: retrain round 9's recipe on train+val (6,604 images) instead of
train alone (5,778) -- a 14% data increase. The val split has never
contributed to fitting weights; every round has spent it purely on early
stopping. On a dataset this small, and with a rare grade-4 class of only 173
training images (val adds 27 more, +16%), the extra data plausibly matters
more than the early-stopping signal does.

Since val is now inside the training set there is no honest held-out split
left to early-stop on (monitoring val loss would be measuring training
loss). Rather than carve out a new one -- which would defeat the purpose --
this trains the fixed 15+45 epoch schedule to completion with no early
stopping. That is defensible here because round 9's cosine schedule decays
to alpha=0.01 of the base LR by the end, so the final epochs barely move the
weights, and round 9's own early stopping (patience 15) rarely fired before
the schedule ended anyway.

Trained 3x with different seeds, because round 20 measured ~0.4pp of
seed-to-seed accuracy noise on this exact recipe -- a single run could not
resolve the ~0.5pp effect we are looking for.
"""
import json
import pathlib
import time

import numpy as np
from tensorflow import keras

from models import unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v25"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v25.jsonl"

SEEDS = [0, 1, 2]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train_one(seed, train_paths, train_labels, epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    keras.utils.set_random_seed(seed)
    print(f"\n===== v25 seed={seed}: train+val ({len(train_paths)} images), no early stopping =====")
    train_ds = train_v9.make_dataset(train_paths, train_labels, augment=True, shuffle=True)
    cw = train_v9.class_weights(train_labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model, base = train_v9.build_model("densenet201")
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss=loss, metrics=["accuracy"])
    model.fit(train_ds, epochs=epochs_head, class_weight=cw, verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(train_paths) // train_v9.BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, epochs=epochs_ft, class_weight=cw, verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"densenet201_299px_trainval_seed{seed}.keras"
    model.save(ckpt_path)
    return ckpt_path, train_time


def main():
    tr_paths, tr_labels = train_v9.list_split("train")
    va_paths, va_labels = train_v9.list_split("val")
    all_paths = tr_paths + va_paths
    all_labels = tr_labels + va_labels
    print(f"train+val size: {len(all_paths)} (train {len(tr_paths)} + val {len(va_paths)})")

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    test_probs_all, auto_probs_all = [], []
    for seed in SEEDS:
        ckpt_path, train_time = train_one(seed, all_paths, all_labels)
        model = keras.models.load_model(
            ckpt_path, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        test_probs = train_v9.predict_tta(model, test_paths)
        auto_probs = train_v9.predict_tta(model, auto_paths)
        test_m = metrics_from_probs(test_labels, test_probs)
        auto_m = metrics_from_probs(auto_labels, auto_probs)
        print(f"--- v25 seed={seed} test(TTA) --- {test_m}")
        print(f"--- v25 seed={seed} auto_test(TTA) --- {auto_m}")
        log_result({"model": f"densenet201_v25_trainval_seed{seed}", "train_time_sec": round(train_time, 1),
                    "test_tta": test_m, "auto_test_tta": auto_m, "checkpoint": str(ckpt_path),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        test_probs_all.append(test_probs)
        auto_probs_all.append(auto_probs)
        keras.backend.clear_session()

    test_accs = [metrics_from_probs(test_labels, p)["accuracy"] for p in test_probs_all]
    auto_accs = [metrics_from_probs(auto_labels, p)["accuracy"] for p in auto_probs_all]
    print("\n===== v25 (train+val) SUMMARY =====")
    print(f"per-seed test acc: {[round(a, 4) for a in test_accs]}  mean={np.mean(test_accs):.4f}  std={np.std(test_accs):.4f}")
    print(f"per-seed auto acc: {[round(a, 4) for a in auto_accs]}  mean={np.mean(auto_accs):.4f}  std={np.std(auto_accs):.4f}")
    print("\ncomparison -- round 20, SAME recipe on train only, 5 seeds:")
    print("  test acc mean=0.6932 std=0.0040   auto acc mean=0.6894 std=0.0037")
    log_result({"model": "densenet201_v25_trainval_summary",
                "test_acc_mean": float(np.mean(test_accs)), "test_acc_std": float(np.std(test_accs)),
                "auto_acc_mean": float(np.mean(auto_accs)), "auto_acc_std": float(np.std(auto_accs))})


if __name__ == "__main__":
    main()
