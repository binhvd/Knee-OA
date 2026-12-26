"""Round 9: retrain the best architecture (DenseNet201) at native 299x299
resolution instead of 224x224 -- the dataset ships both, and higher
resolution may better preserve the fine joint-space/osteophyte detail KL
grading depends on. Uses the best recipe found so far: SGD + light
augmentation + ordinal-aware loss (round 5's combo), full uncleaned data.
Self-contained (own local IMG_SIZE) so it doesn't disturb the validated
224px pipeline other rounds depend on.
"""
import json
import sys
import time
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs

IMG_SIZE = (299, 299)
NUM_CLASSES = 5
BATCH_SIZE = 48  # slightly smaller than 224px runs; 299px tensors are ~1.8x bigger
DATA_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "KneeXrayData" / "ClsKLData" / "kneeKL299"

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v9"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v9.jsonl"

GRADE_VALUES = tf.constant([0.0, 1.0, 2.0, 3.0, 4.0])


def list_split(split):
    paths, labels = [], []
    for c in range(NUM_CLASSES):
        d = DATA_ROOT / split / str(c)
        for p in sorted(d.glob("*.png")):
            paths.append(str(p))
            labels.append(c)
    return paths, labels


def class_weights(labels):
    counts = [labels.count(i) for i in range(NUM_CLASSES)]
    total = sum(counts)
    return {i: total / (NUM_CLASSES * c) for i, c in enumerate(counts)}


def _load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_png(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return img, label


def _augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.15)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    image = tf.image.resize_with_crop_or_pad(image, IMG_SIZE[0] + 24, IMG_SIZE[1] + 24)
    image = tf.image.random_crop(image, [*IMG_SIZE, 3])
    return image, label


def make_dataset(paths, labels, batch_size=BATCH_SIZE, augment=False, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(backbone_name):
    ctor, preprocess = BACKBONES[backbone_name]
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.RandomRotation(0.015, fill_mode="constant", fill_value=0.0)(inputs)
    x = layers.Lambda(preprocess)(x)
    base = ctor(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def ordinal_aware_loss(lambda_reg=0.3):
    def loss_fn(y_true, y_pred):
        y_true_f = tf.cast(y_true, tf.float32)
        ce = keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        expected = tf.reduce_sum(y_pred * GRADE_VALUES, axis=-1)
        mse = tf.square(expected - y_true_f)
        return ce + lambda_reg * mse
    return loss_fn


def predict_tta(model, paths):
    ds_plain = make_dataset(paths, [0] * len(paths))
    probs_plain = model.predict(ds_plain, verbose=0)
    ds_flip = make_dataset(paths, [0] * len(paths)).map(lambda x, y: (tf.image.flip_left_right(x), y))
    probs_flip = model.predict(ds_flip, verbose=0)
    return (probs_plain + probs_flip) / 2.0


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def main(backbone_name="densenet201", epochs_head=15, epochs_ft=45, lambda_reg=0.3):
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    print(f"\n===== v9 (299px, SGD + ordinal loss): {backbone_name} =====")
    train_ds = make_dataset(train_paths, train_labels, augment=True, shuffle=True)
    val_ds = make_dataset(val_paths, val_labels)
    cw = class_weights(train_labels)
    loss = ordinal_aware_loss(lambda_reg)

    model, base = build_model(backbone_name)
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

    ckpt_path = CKPT_DIR / f"{backbone_name}_299px.keras"
    model.save(ckpt_path)

    test_probs = predict_tta(model, test_paths)
    auto_probs = predict_tta(model, auto_paths)
    test_m = metrics_from_probs(test_labels, test_probs)
    auto_m = metrics_from_probs(auto_labels, auto_probs)
    print(f"--- {backbone_name}_v9_299px test(TTA) --- {test_m}")
    print(f"--- {backbone_name}_v9_299px auto_test(TTA) --- {auto_m}")
    log_result({"model": f"{backbone_name}_v9_299px", "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m,
                "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
