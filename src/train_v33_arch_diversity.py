"""Round 33: add architecture diversity to the round-31 ensemble.

Rounds 17-32 established the governing pattern: *configuration* diversity
pays, *stochastic* diversity does not. Seed bagging (round 20) and combining
overlapping levers (round 32) both added nothing, while members differing in
data or objective (CV folds, class weighting on/off) did. Every member of the
round-31 ensemble is nonetheless a DenseNet201, so architecture is the one
large diversity axis left completely untouched at this resolution.

ConvNeXtTiny and EfficientNetB3 have only ever been trained here at 224px
under the old round-5 recipe, where they scored 0.644 and 0.636 standalone
versus DenseNet201's 0.682. Standalone weakness is not disqualifying --
round 11's ablation showed ConvNeXtTiny was the weakest member of that
ensemble and still could not be removed without cost, because its errors
were decorrelated from the DenseNet members. These are retrained at 299px
with the round-25 recipe (train+val, fixed 15+45 schedule, no early
stopping, class weighting ON to protect macro F1) so they slot in as new
families alongside the existing four.

EfficientNetB3's native resolution is 300px, so 299 suits it better than the
224 it was previously trained at. ConvNeXt's preprocessing is an anonymous
lambda, so its checkpoints need safe_mode=False on load (the failure that
broke round 17).

2 seeds per architecture: enough to average out the ~0.25-0.4pp seed noise
without spending an hour per architecture.
"""
import json
import os
import pathlib
import time

import numpy as np
from tensorflow import keras

from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v33"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v33.jsonl"

ARCHS = os.environ.get("V33_ARCHS", "convnexttiny,efficientnetb3").split(",")
SEEDS = [0, 1]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_arch_model(arch, ckpt_path):
    """Each backbone's preprocess_input is an ordinary named function that
    Keras serializes by name only, so it has to be supplied on load or
    deserialization of the Lambda layer fails (the round-17 failure mode).
    ConvNeXt's is an anonymous lambda, which additionally needs safe_mode
    off."""
    return keras.models.load_model(
        ckpt_path, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": BACKBONES[arch][1]},
    )


def train_one(arch, seed, paths, labels, epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    ckpt_path = CKPT_DIR / f"{arch}_299px_trainval_seed{seed}.keras"
    if ckpt_path.exists():
        print(f"\n===== v33 [{arch}] seed={seed}: reusing existing checkpoint =====")
        return ckpt_path, 0.0
    keras.utils.set_random_seed(seed)
    print(f"\n===== v33 [{arch}] seed={seed}: 299px, train+val ({len(paths)} images) =====")
    train_ds = train_v9.make_dataset(paths, labels, augment=True, shuffle=True)
    cw = train_v9.class_weights(labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model, base = train_v9.build_model(arch)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(train_ds, epochs=epochs_head, class_weight=cw, verbose=2)

    unfreeze_for_finetune(base)
    steps_per_epoch = max(1, len(paths) // train_v9.BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, epochs=epochs_ft, class_weight=cw, verbose=2)
    train_time = time.time() - t0

    model.save(ckpt_path)
    return ckpt_path, train_time


def main():
    tr_p, tr_l = train_v9.list_split("train")
    va_p, va_l = train_v9.list_split("val")
    paths, labels = tr_p + va_p, tr_l + va_l

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    for arch in ARCHS:
        test_probs, auto_probs = [], []
        for seed in SEEDS:
            ckpt_path, train_time = train_one(arch, seed, paths, labels)
            model = load_arch_model(arch, ckpt_path)
            tp = train_v9.predict_tta(model, test_paths)
            ap = train_v9.predict_tta(model, auto_paths)
            tm = metrics_from_probs(test_labels, tp)
            am = metrics_from_probs(auto_labels, ap)
            print(f"--- v33 [{arch}] seed={seed} test(TTA) --- {tm}")
            print(f"--- v33 [{arch}] seed={seed} auto_test(TTA) --- {am}")
            log_result({"model": f"{arch}_v33_299px_seed{seed}", "train_time_sec": round(train_time, 1),
                        "test_tta": tm, "auto_test_tta": am, "checkpoint": str(ckpt_path),
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            test_probs.append(tp)
            auto_probs.append(ap)
            keras.backend.clear_session()

        bt = np.mean(test_probs, axis=0)
        ba = np.mean(auto_probs, axis=0)
        tm, am = metrics_from_probs(test_labels, bt), metrics_from_probs(auto_labels, ba)
        print(f"\n===== v33 [{arch}] {len(SEEDS)}-seed family =====\ntest: {tm}\nauto: {am}")
        log_result({"model": f"{arch}_v33_family", "test_tta": tm, "auto_test_tta": am})
        np.savez(RESULTS_DIR / f"v33_{arch}_probs.npz", test=bt, auto=ba)

    print("\nreference (299px DenseNet201 families): v24_cv 0.7156, v25 0.7216, v29 0.7198, v30 0.7192 test acc")
    print("round 31 4-family ensemble: test 0.7264 f1 0.7201 qwk 0.8621 | auto 0.7156 f1 0.7167 qwk 0.8575")


if __name__ == "__main__":
    main()
