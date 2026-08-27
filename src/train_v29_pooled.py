"""Round 29: does adding the Gornale data actually improve accuracy on our
test set?

Round 28 found our model transfers to Gornale with QWK 0.59 but accuracy
0.32, and the confusion matrix shows a systematic offset -- Gornale's
grade 0/1 is graded 2/3 by our model. The severity *ordering* transfers; the
*calibration* does not. That predicts naive pooling should hurt, because
identical images would carry conflicting labels across the two sources.

Rather than argue the point, this measures it, with two arms:

  pooled_naive  -- concatenate Gornale's 1,455 single-knee images into
                   train+val and train exactly as round 25 did. This is the
                   "just add more data" approach and the thing most people
                   would try first.
  pooled_2head  -- shared DenseNet201 backbone, two separate 5-class softmax
                   heads, one per dataset; each image is supervised only
                   through its own dataset's head. The backbone still learns
                   from all 8,059 images, but each dataset keeps its own
                   calibration, which is exactly the mismatch round 28
                   identified. Evaluation always uses the OAI head.

Baseline is round 25 (identical recipe, our data only, 3 seeds): test acc
0.7079 +/- 0.0024, auto acc 0.6968 +/- 0.0025. Both arms run 3 seeds so the
comparison is not swamped by the ~0.25pp seed noise.
"""
import json
import os
import pathlib
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9
from gornale_v28_crossdataset import list_gornale

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v29"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v29.jsonl"

SEEDS = [0, 1, 2]
IMG_SIZE = (299, 299)
NUM_CLASSES = 5
BATCH_SIZE = train_v9.BATCH_SIZE


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def _load_any(path, label, source):
    """Decodes both our 8-bit square crops and Gornale's 16-bit wide crops,
    normalizing range and shape to a common 299x299 float tensor."""
    img = tf.io.read_file(path)
    img = tf.io.decode_png(img, channels=3, dtype=tf.dtypes.uint16)
    img = tf.cast(img, tf.float32)
    mx = tf.reduce_max(img)
    img = tf.cond(mx > 255.0, lambda: img * (255.0 / mx), lambda: img)
    img = tf.image.resize(img, IMG_SIZE)
    return img, label, source


def _augment(img, label, source):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE[0] + 24, IMG_SIZE[1] + 24)
    img = tf.image.random_crop(img, [*IMG_SIZE, 3])
    return img, label, source


def make_dataset(paths, labels, sources, augment=False, shuffle=False, two_head=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels, sources))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load_any, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    if two_head:
        # supervise each head only on its own dataset: sample_weight 0 elsewhere
        def to_two_head(img, label, source):
            oai = tf.cast(tf.equal(source, 0), tf.float32)
            return img, {"oai": label, "gor": label}, {"oai": oai, "gor": 1.0 - oai}
        ds = ds.map(to_two_head, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda i, l, s: (i, l), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model(two_head=False):
    ctor, preprocess = BACKBONES["densenet201"]
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.RandomRotation(0.015, fill_mode="constant", fill_value=0.0)(inputs)
    x = layers.Lambda(preprocess)(x)
    base = ctor(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(0.4)(x)
    if two_head:
        # Keras 3 resolves dict-keyed losses/targets against the model's output
        # *structure*, so the outputs must be a dict too -- a list of named
        # layers is not enough and fails with KeyError at fit() time.
        outs = {"oai": layers.Dense(NUM_CLASSES, activation="softmax", name="oai")(x),
                "gor": layers.Dense(NUM_CLASSES, activation="softmax", name="gor")(x)}
        return keras.Model(inputs, outs), base
    return keras.Model(inputs, layers.Dense(NUM_CLASSES, activation="softmax")(x)), base


def predict_tta(model, paths, two_head=False):
    n = len(paths)
    ds = make_dataset(paths, [0] * n, [0] * n)
    def run(d):
        p = model.predict(d, verbose=0)
        return p["oai"] if two_head else p
    plain = run(ds)
    flip = run(ds.map(lambda x, y: (tf.image.flip_left_right(x), y)))
    return (plain + flip) / 2.0


def train_one(seed, arm, paths, labels, sources, epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    keras.utils.set_random_seed(seed)
    two_head = (arm == "pooled_2head")
    print(f"\n===== v29 [{arm}] seed={seed}: {len(paths)} images "
          f"(OAI {sources.count(0)}, Gornale {sources.count(1)}) =====")

    train_ds = make_dataset(paths, labels, sources, augment=True, shuffle=True, two_head=two_head)
    cw = train_v9.class_weights(labels)
    ordinal = train_v9.ordinal_aware_loss(lambda_reg)
    steps_per_epoch = max(1, len(paths) // BATCH_SIZE)

    model, base = build_model(two_head=two_head)
    loss = {"oai": ordinal, "gor": ordinal} if two_head else ordinal
    # metrics must mirror the output structure too, for the same reason as loss
    metrics = {"oai": ["accuracy"], "gor": ["accuracy"]} if two_head else ["accuracy"]
    # class_weight is not supported alongside per-head sample weights, so the
    # two-head arm cannot use it. That makes "no class weighting" a confound
    # bundled into that arm, which the oai_only_nocw control isolates: same
    # recipe, class weighting off, but no Gornale data.
    use_cw = arm not in ("pooled_2head", "oai_only_nocw")
    fit_kw = {"class_weight": cw} if use_cw else {}

    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=metrics)
    model.fit(train_ds, epochs=epochs_head, steps_per_epoch=steps_per_epoch, verbose=2, **fit_kw)

    unfreeze_for_finetune(base)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps_per_epoch, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True),
                  loss=loss, metrics=metrics)
    t0 = time.time()
    model.fit(train_ds, epochs=epochs_ft, steps_per_epoch=steps_per_epoch, verbose=2, **fit_kw)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / f"densenet201_299px_{arm}_seed{seed}.keras"
    model.save(ckpt_path)
    return ckpt_path, train_time, two_head


def main():
    tr_p, tr_l = train_v9.list_split("train")
    va_p, va_l = train_v9.list_split("val")
    oai_paths, oai_labels = tr_p + va_p, tr_l + va_l
    gor_paths, gor_labels = list_gornale()
    print(f"OAI train+val: {len(oai_paths)}   Gornale single-knee: {len(gor_paths)}")

    paths = oai_paths + gor_paths
    labels = oai_labels + list(gor_labels)
    sources = [0] * len(oai_paths) + [1] * len(gor_paths)

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    arms = os.environ.get("V29_ARMS", "pooled_naive,pooled_2head").split(",")
    for arm in arms:
        if arm == "oai_only_nocw":
            arm_paths, arm_labels, arm_sources = oai_paths, oai_labels, [0] * len(oai_paths)
        else:
            arm_paths, arm_labels, arm_sources = paths, labels, sources
        test_accs, auto_accs, test_probs_all, auto_probs_all = [], [], [], []
        for seed in SEEDS:
            ckpt_path, train_time, two_head = train_one(seed, arm, arm_paths, arm_labels, arm_sources)
            model = keras.models.load_model(
                ckpt_path, compile=False, safe_mode=False,
                custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
            )
            tp = predict_tta(model, test_paths, two_head)
            ap = predict_tta(model, auto_paths, two_head)
            tm = metrics_from_probs(test_labels, tp)
            am = metrics_from_probs(auto_labels, ap)
            print(f"--- v29 [{arm}] seed={seed} test(TTA) --- {tm}")
            print(f"--- v29 [{arm}] seed={seed} auto_test(TTA) --- {am}")
            log_result({"model": f"densenet201_v29_{arm}_seed{seed}", "train_time_sec": round(train_time, 1),
                        "test_tta": tm, "auto_test_tta": am, "checkpoint": str(ckpt_path),
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            test_accs.append(tm["accuracy"]); auto_accs.append(am["accuracy"])
            test_probs_all.append(tp); auto_probs_all.append(ap)
            keras.backend.clear_session()

        bag_t = metrics_from_probs(test_labels, np.mean(test_probs_all, axis=0))
        bag_a = metrics_from_probs(auto_labels, np.mean(auto_probs_all, axis=0))
        print(f"\n===== v29 [{arm}] SUMMARY =====")
        print(f"per-seed test acc: {[round(a,4) for a in test_accs]}  mean={np.mean(test_accs):.4f} std={np.std(test_accs):.4f}")
        print(f"per-seed auto acc: {[round(a,4) for a in auto_accs]}  mean={np.mean(auto_accs):.4f} std={np.std(auto_accs):.4f}")
        print(f"3-seed bag test: {bag_t}")
        print(f"3-seed bag auto: {bag_a}")
        log_result({"model": f"densenet201_v29_{arm}_3seed_bag", "test_tta": bag_t, "auto_test_tta": bag_a})

    print("\nbaseline (round 25, our data only, 3 seeds): test acc mean=0.7079 std=0.0024, "
          "auto acc mean=0.6968 std=0.0025")


if __name__ == "__main__":
    main()
