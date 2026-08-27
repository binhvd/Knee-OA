"""Round 27: does class-balanced oversampling improve grade 1?

Context and honest prior: every round so far already applies
inverse-frequency `class_weight`, and loss reweighting and duplication
oversampling are equivalent in expectation -- both equalize each class's
total contribution to the gradient. So naive oversampling should be largely
redundant. Two things make it worth actually measuring:

 (1) Augmentation diversity. Reweighting multiplies one view's loss by k;
     oversampling instead shows the image k times, and because augmentation
     is stochastic each repeat is a *different* view (different rotation,
     flip, brightness, contrast, crop). That is genuinely more signal per
     minority image, not just a bigger coefficient on the same signal.
 (2) Over-correction. Balanced sampling *plus* the existing class weights
     stacks the two corrections, pushing past parity into actively
     over-emphasizing grade 1. Round 22 showed that over-emphasizing grade 1
     at *decision* time is unprofitable, but doing it during training changes
     the learned features rather than just moving a boundary, so it is a
     different question.

Baseline is round 25 (same recipe, train+val, no early stopping, 3 seeds):
test acc 0.7079 +/- 0.0024, auto acc 0.6968 +/- 0.0025, and the round 24+25
grade-1 recall of 0.412 is the number to beat.

Sampling is done with tf.data.Dataset.sample_from_datasets over per-class
streams at uniform probability, with epoch length pinned to the original
dataset size. That keeps compute per epoch identical to the baseline, so the
comparison isn't confounded by one arm simply training on ~2x more batches.
Each variant runs 3 seeds, because round 20 measured seed noise of ~0.25-0.4pp
on this recipe -- a single run cannot resolve the effect size in question.
"""
import json
import pathlib
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix

from models import unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v27"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v27.jsonl"

SEEDS = [0, 1, 2]
NUM_CLASSES = 5


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def make_balanced_dataset(paths, labels, batch_size=train_v9.BATCH_SIZE):
    """Per-class infinite streams sampled at uniform probability, so every
    batch is class-balanced in expectation. Repeats of a minority image get
    independently sampled augmentations."""
    paths = np.array(paths)
    labels = np.array(labels)
    streams = []
    for c in range(NUM_CLASSES):
        idx = np.where(labels == c)[0]
        ds = tf.data.Dataset.from_tensor_slices((paths[idx], labels[idx]))
        ds = ds.shuffle(len(idx), reshuffle_each_iteration=True).repeat()
        streams.append(ds)
    ds = tf.data.Dataset.sample_from_datasets(streams, weights=[1.0 / NUM_CLASSES] * NUM_CLASSES)
    ds = ds.map(train_v9._load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(train_v9._augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def train_one(seed, variant, paths, labels, epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    keras.utils.set_random_seed(seed)
    use_class_weight = (variant == "balanced_plus_weights")
    print(f"\n===== v27 [{variant}] seed={seed}: {len(paths)} images, "
          f"balanced sampling, class_weight={'on' if use_class_weight else 'off'} =====")

    train_ds = make_balanced_dataset(paths, labels)
    cw = train_v9.class_weights(labels) if use_class_weight else None
    steps_per_epoch = max(1, len(paths) // train_v9.BATCH_SIZE)
    loss = train_v9.ordinal_aware_loss(lambda_reg)

    model, base = train_v9.build_model("densenet201")
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss=loss, metrics=["accuracy"])
    model.fit(train_ds, epochs=epochs_head, steps_per_epoch=steps_per_epoch,
              class_weight=cw, verbose=2)

    unfreeze_for_finetune(base)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, epochs=epochs_ft, steps_per_epoch=steps_per_epoch,
              class_weight=cw, verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"densenet201_299px_{variant}_seed{seed}.keras"
    model.save(ckpt_path)
    return ckpt_path, train_time


def main():
    tr_paths, tr_labels = train_v9.list_split("train")
    va_paths, va_labels = train_v9.list_split("val")
    paths = tr_paths + va_paths
    labels = tr_labels + va_labels
    counts = [labels.count(c) for c in range(NUM_CLASSES)]
    print(f"train+val: {len(paths)} images, per-class counts={counts}")

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    summary = {}
    for variant in ("balanced_only", "balanced_plus_weights"):
        test_probs_all, auto_probs_all, g1_recalls = [], [], []
        for seed in SEEDS:
            ckpt_path, train_time = train_one(seed, variant, paths, labels)
            model = keras.models.load_model(
                ckpt_path, compile=False, safe_mode=False,
                custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
            )
            test_probs = train_v9.predict_tta(model, test_paths)
            auto_probs = train_v9.predict_tta(model, auto_paths)
            test_m = metrics_from_probs(test_labels, test_probs)
            auto_m = metrics_from_probs(auto_labels, auto_probs)
            cm = confusion_matrix(test_labels, np.argmax(test_probs, axis=1), labels=list(range(NUM_CLASSES)))
            g1 = cm[1, 1] / cm[1].sum()
            print(f"--- v27 [{variant}] seed={seed} test(TTA) --- {test_m}  grade1_recall={g1:.4f}")
            print(f"--- v27 [{variant}] seed={seed} auto_test(TTA) --- {auto_m}")
            log_result({"model": f"densenet201_v27_{variant}_seed{seed}", "train_time_sec": round(train_time, 1),
                        "test_tta": test_m, "auto_test_tta": auto_m, "test_grade1_recall": float(g1),
                        "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            test_probs_all.append(test_probs)
            auto_probs_all.append(auto_probs)
            g1_recalls.append(g1)
            keras.backend.clear_session()

        bag_test = np.mean(test_probs_all, axis=0)
        bag_auto = np.mean(auto_probs_all, axis=0)
        bag_test_m = metrics_from_probs(test_labels, bag_test)
        bag_auto_m = metrics_from_probs(auto_labels, bag_auto)
        cm = confusion_matrix(test_labels, np.argmax(bag_test, axis=1), labels=list(range(NUM_CLASSES)))
        bag_g1 = cm[1, 1] / cm[1].sum()
        summary[variant] = {
            "test_accs": [metrics_from_probs(test_labels, p)["accuracy"] for p in test_probs_all],
            "auto_accs": [metrics_from_probs(auto_labels, p)["accuracy"] for p in auto_probs_all],
            "g1_recalls": g1_recalls,
            "bag_test": bag_test_m, "bag_auto": bag_auto_m, "bag_g1": float(bag_g1),
        }
        np.savez(RESULTS_DIR / f"v27_{variant}_probs.npz", test=bag_test, auto=bag_auto)
        log_result({"model": f"densenet201_v27_{variant}_3seed_bag", "test_tta": bag_test_m,
                    "auto_test_tta": bag_auto_m, "test_grade1_recall": float(bag_g1)})

    print("\n\n===== v27 SUMMARY =====")
    print("baseline (round 25, class_weight only, no balanced sampling, 3 seeds):")
    print("  test acc mean=0.7079 std=0.0024   auto acc mean=0.6968 std=0.0025")
    print("  round 24+25 bag grade-1 recall (test) = 0.412, macro f1 = 0.733")
    for variant, s in summary.items():
        print(f"\n{variant}:")
        print(f"  per-seed test acc: {[round(a, 4) for a in s['test_accs']]}  "
              f"mean={np.mean(s['test_accs']):.4f}  std={np.std(s['test_accs']):.4f}")
        print(f"  per-seed auto acc: {[round(a, 4) for a in s['auto_accs']]}  "
              f"mean={np.mean(s['auto_accs']):.4f}  std={np.std(s['auto_accs']):.4f}")
        print(f"  per-seed grade-1 recall (test): {[round(r, 4) for r in s['g1_recalls']]}  "
              f"mean={np.mean(s['g1_recalls']):.4f}")
        print(f"  3-seed bag test: {s['bag_test']}  grade1_recall={s['bag_g1']:.4f}")
        print(f"  3-seed bag auto: {s['bag_auto']}")


if __name__ == "__main__":
    main()
