"""Round 16: Vision Transformer via keras_hub (no ViT in keras.applications).
Uses a pretrained ViT-Base/16 (ImageNet) classification head swapped to our
5 classes, transfer-learned with the same recipe family that's won every
round (SGD + momentum, frozen-then-unfreeze, ordinal-aware loss). Self
-contained like train_v9/v13 to avoid disturbing the validated pipeline.
"""
import json
import sys
import time
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
import keras_hub

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, NUM_CLASSES
from train_v2 import metrics_from_probs
from train_v5 import ordinal_aware_loss

IMG_SIZE = (224, 224)
BATCH_SIZE = 32  # ViT-Base is heavier per-image than the CNNs used so far
PRESET = "vit_base_patch16_224_imagenet"

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v16"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v16.jsonl"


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


def predict_tta(model, paths):
    ds_plain = make_dataset(paths, [0] * len(paths))
    probs_plain = model.predict(ds_plain, verbose=0)
    ds_flip = make_dataset(paths, [0] * len(paths)).map(lambda x, y: (tf.image.flip_left_right(x), y))
    probs_flip = model.predict(ds_flip, verbose=0)
    return (probs_plain + probs_flip) / 2.0


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def main(epochs_head=15, epochs_ft=30, lambda_reg=0.3):
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    print(f"\n===== v16 (ViT-Base/16, SGD + ordinal): {PRESET} =====")
    model = keras_hub.models.ImageClassifier.from_preset(PRESET, num_classes=NUM_CLASSES, activation="softmax")

    train_ds = make_dataset(train_paths, train_labels, augment=True, shuffle=True)
    val_ds = make_dataset(val_paths, val_labels)
    cw = class_weights(train_labels)
    loss = ordinal_aware_loss(lambda_reg)

    model.backbone.trainable = False
    head_opt = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True)
    model.compile(optimizer=head_opt, loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
              verbose=2)

    model.backbone.trainable = True
    steps_per_epoch = max(1, len(train_paths) // BATCH_SIZE)
    lr_schedule = keras.optimizers.schedules.CosineDecay(1e-5, epochs_ft * steps_per_epoch, alpha=0.01)
    ft_opt = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=ft_opt, loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
              verbose=2)
    train_time = time.time() - t0

    ckpt_path = CKPT_DIR / "vit_base16.keras"
    model.save(ckpt_path)

    test_probs = predict_tta(model, test_paths)
    auto_probs = predict_tta(model, auto_paths)
    test_m = metrics_from_probs(test_labels, test_probs)
    auto_m = metrics_from_probs(auto_labels, auto_probs)
    print(f"--- vit_base16_v16 test(TTA) --- {test_m}")
    print(f"--- vit_base16_v16 auto_test(TTA) --- {auto_m}")
    log_result({"model": "vit_base16_v16", "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m,
                "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
