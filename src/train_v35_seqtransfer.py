"""Round 35: sequential transfer -- pretrain on Gornale, fine-tune on OAI.

The dataset search came up nearly empty: the popular Kaggle/Mendeley KL sets
(9,786 images at 224px) are re-hosts of Chen's OAI subset, i.e. our own data,
so training on them would leak our test set; the Zenodo knee-osteoporosis set
is bilateral full-limb views with osteoporosis labels, not KL joint crops; and
full OAI/MOST need credentialed data-use applications. Gornale remains the only
genuine alternative cohort available, and round 29 showed pooling it in does
not help: naive pooling injected conflicting labels (Gornale's grade 0/1 is our
grade 2/3), and the two-head variant's apparent gain was really the
class-weighting confound.

Sequential transfer is the standard remedy for exactly that label shift and has
not been tried. Pretraining on Gornale, then re-initialising the head and
fine-tuning entirely on OAI, means the final calibration is 100% OAI -- no
conflicting supervision survives into the end state -- while the backbone still
carries features learned from a second cohort's radiographs.

The secondary motive matters more than the primary one. Rounds 31/33 showed
the reliable lever in this project is decorrelated ensemble members: adding
EfficientNetB3 helped despite scoring 7.5pp below every DenseNet family. A
Gornale-pretrained DenseNet201 starts from a different point in weight space
than an ImageNet-pretrained one, so even if it is no better standalone it is a
candidate new family.
"""
import json
import pathlib
import time

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9
from gornale_v28_crossdataset import list_gornale

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v35"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v35.jsonl"

SEEDS = [0, 1]
IMG_SIZE = (299, 299)


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_ckpt(path):
    return keras.models.load_model(
        path, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": BACKBONES["densenet201"][1]},
    )


def pretrain_on_gornale(seed, epochs_head=10, epochs_ft=25, lambda_reg=0.3):
    """Stage A: standard transfer learning on Gornale's own KL labels."""
    ckpt = CKPT_DIR / f"gornale_pretrained_seed{seed}.keras"
    if ckpt.exists():
        print(f"\n===== v35 stage A seed={seed}: reusing Gornale-pretrained checkpoint =====")
        return ckpt
    keras.utils.set_random_seed(seed)
    paths, labels = list_gornale()
    labels = list(labels)
    print(f"\n===== v35 stage A seed={seed}: pretraining on Gornale ({len(paths)} images) =====")
    ds = train_v9.make_dataset(paths, labels, augment=True, shuffle=True)
    cw = train_v9.class_weights(labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model, base = train_v9.build_model("densenet201")
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(ds, epochs=epochs_head, class_weight=cw, verbose=2)

    unfreeze_for_finetune(base)
    steps = max(1, len(paths) // train_v9.BATCH_SIZE)
    sched = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=sched, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(ds, epochs=epochs_ft, class_weight=cw, verbose=2)
    model.save(ckpt)
    keras.backend.clear_session()
    return ckpt


def finetune_on_oai(seed, gornale_ckpt, paths, labels, epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    """Stage B: rebuild the model with a FRESH 5-class head, copy in the
    Gornale-pretrained backbone weights, then train the round-25 recipe on OAI.
    Discarding the head is what removes Gornale's calibration from the final
    model; only the learned features carry over."""
    ckpt = CKPT_DIR / f"densenet201_299px_gornalepre_seed{seed}.keras"
    if ckpt.exists():
        print(f"\n===== v35 stage B seed={seed}: reusing fine-tuned checkpoint =====")
        return ckpt, 0.0
    keras.utils.set_random_seed(seed)
    print(f"\n===== v35 stage B seed={seed}: fine-tuning on OAI ({len(paths)} images) =====")

    pre = load_ckpt(gornale_ckpt)
    pre_base = pre.get_layer("densenet201")

    model, base = train_v9.build_model("densenet201")
    base.set_weights(pre_base.get_weights())
    del pre, pre_base

    ds = train_v9.make_dataset(paths, labels, augment=True, shuffle=True)
    cw = train_v9.class_weights(labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(ds, epochs=epochs_head, class_weight=cw, verbose=2)

    unfreeze_for_finetune(base)
    steps = max(1, len(paths) // train_v9.BATCH_SIZE)
    sched = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=sched, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(ds, epochs=epochs_ft, class_weight=cw, verbose=2)
    train_time = time.time() - t0
    model.save(ckpt)
    return ckpt, train_time


def main():
    tr_p, tr_l = train_v9.list_split("train")
    va_p, va_l = train_v9.list_split("val")
    paths, labels = tr_p + va_p, tr_l + va_l
    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    test_probs, auto_probs = [], []
    for seed in SEEDS:
        g_ckpt = pretrain_on_gornale(seed)
        ckpt, train_time = finetune_on_oai(seed, g_ckpt, paths, labels)
        keras.backend.clear_session()

        model = load_ckpt(ckpt)
        tp = train_v9.predict_tta(model, test_paths)
        ap = train_v9.predict_tta(model, auto_paths)
        tm, am = metrics_from_probs(test_labels, tp), metrics_from_probs(auto_labels, ap)
        print(f"--- v35 seed={seed} test(TTA) --- {tm}")
        print(f"--- v35 seed={seed} auto_test(TTA) --- {am}")
        log_result({"model": f"densenet201_v35_gornalepre_seed{seed}", "train_time_sec": round(train_time, 1),
                    "test_tta": tm, "auto_test_tta": am, "checkpoint": str(ckpt),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        test_probs.append(tp)
        auto_probs.append(ap)
        keras.backend.clear_session()

    bt, ba = np.mean(test_probs, axis=0), np.mean(auto_probs, axis=0)
    tm, am = metrics_from_probs(test_labels, bt), metrics_from_probs(auto_labels, ba)
    print(f"\n===== v35 Gornale-pretrained family ({len(SEEDS)} seeds) =====\ntest: {tm}\nauto: {am}")
    log_result({"model": "densenet201_v35_gornalepre_family", "test_tta": tm, "auto_test_tta": am})
    np.savez(RESULTS_DIR / "v35_gornalepre_probs.npz", test=bt, auto=ba)

    print("\nreference: v25 (ImageNet-pretrained, same recipe) test 0.7216 | 6-family ensemble test 0.7301 auto 0.7163")


if __name__ == "__main__":
    main()
