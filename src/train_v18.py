"""Round 18: try a genuine pairwise ranking loss instead of round 5's
MSE-based ordinal-aware loss. Round 5 approximated ordinality with an MSE
penalty on the softmax's expected grade value E[grade] = sum(p_k * k) --
that only pushes the *mean* of the distribution toward the right value, it
never directly penalizes an actual order violation between two images (e.g.
a grade-1 image scoring a higher expected grade than a grade-3 image in the
same batch). A weighted pairwise ranking loss instead compares every pair of
images in a batch and penalizes cases where the expected-grade score doesn't
respect the true grade order, weighted by how far apart the two true grades
are -- grade-0-vs-4 mix-ups cost 4x as much as grade-2-vs-3, the same
distance intuition QWK itself is built on. Same recipe that's won every
round since (SGD + light augmentation + frozen-BN fine-tune), DenseNet201,
224px, full uncleaned data. Direct comparison against round 5's CE+MSE
result (68.2% acc, QWK 0.842) and round 4's plain-CE result -- the only
difference is the loss.
"""
import sys
import json
import time
import pathlib

import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, class_weights
from models import build_transfer_model, unfreeze_for_finetune
from train_v2 import predict_tta, metrics_from_probs, BATCH_SIZE

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v18"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v18.jsonl"

GRADE_VALUES = tf.constant([0.0, 1.0, 2.0, 3.0, 4.0])


def weighted_rank_loss(lambda_rank=0.3, margin=0.2):
    """CE + a distance-weighted pairwise ranking penalty on the softmax's
    expected grade value. For every pair (i, j) in the batch with different
    true grades, the model pays unless its expected-grade score orders them
    the same way as the true grades by at least `margin`; the penalty is
    scaled by |grade_i - grade_j|.
    """
    def loss_fn(y_true, y_pred):
        y_true_f = tf.cast(y_true, tf.float32)
        ce = keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        expected = tf.reduce_sum(y_pred * GRADE_VALUES, axis=-1)

        yi = tf.expand_dims(y_true_f, 1)
        yj = tf.expand_dims(y_true_f, 0)
        si = tf.expand_dims(expected, 1)
        sj = tf.expand_dims(expected, 0)

        grade_diff = yi - yj
        sign = tf.sign(grade_diff)
        score_diff = si - sj
        pair_loss = tf.nn.relu(margin - sign * score_diff)
        weight = tf.abs(grade_diff)
        mask = tf.cast(tf.not_equal(sign, 0.0), tf.float32)

        denom = tf.reduce_sum(weight * mask) + 1e-8
        rank_loss = tf.reduce_sum(pair_loss * weight * mask) / denom

        return ce + lambda_rank * rank_loss
    return loss_fn


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def main(model_name="densenet201", epochs_head=15, epochs_ft=45, lambda_rank=0.3):
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    print(f"\n===== v18 (SGD + weighted pairwise rank loss, lambda={lambda_rank}): {model_name} =====")
    train_ds = make_dataset_from_paths(train_paths, train_labels, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, batch_size=BATCH_SIZE)
    cw = class_weights(train_labels)
    loss = weighted_rank_loss(lambda_rank)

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

    ckpt_path = CKPT_DIR / f"{model_name}_weighted_rank.keras"
    model.save(ckpt_path)

    test_probs = predict_tta(model, test_paths)
    auto_probs = predict_tta(model, auto_paths)
    test_m = metrics_from_probs(test_labels, test_probs)
    auto_m = metrics_from_probs(auto_labels, auto_probs)
    print(f"--- {model_name}_v18_weighted_rank test(TTA) --- {test_m}")
    print(f"--- {model_name}_v18_weighted_rank auto_test(TTA) --- {auto_m}")
    log_result({"model": f"{model_name}_v18_weighted_rank", "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m,
                "checkpoint": str(ckpt_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
