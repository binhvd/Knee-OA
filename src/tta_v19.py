"""Round 19: does richer test-time augmentation help? Every prior round's
TTA is 2-view (original + horizontal flip). Training used a specific "light
augmentation" distribution -- flip + ~5 deg rotation + mild contrast jitter,
deliberately no zoom/crop since that crops the diagnostic joint-space detail
out of frame. The principled TTA extension is to average over views drawn
from that *same* distribution (not something new/untested), so this tries a
6-view TTA: identity, h-flip, rotate +5.4deg, rotate -5.4deg, contrast x1.15,
contrast x0.85. Compared against the current 2-view flip-only TTA on (a) the
best single model (densenet201_v9_299px) and (b) the round-11 5-model
ensemble.
"""
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier

from data import list_split as list_split_224
from train_v2 import predict_tta as predict_tta_flip_224, metrics_from_probs
from train_v5 import ordinal_aware_loss
from train_v7 import build_densenet_extractor, extract_features
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

NN_CHECKPOINTS_224 = {
    "densenet201_v4_sgd": (RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras", None),
    "densenet201_v5_ordinal": (RESULTS_DIR / "checkpoints_v5" / "densenet201_ordinal.keras", ordinal_aware_loss(0.3)),
    "convnexttiny_v5_ordinal": (RESULTS_DIR / "checkpoints_v5" / "convnexttiny_ordinal.keras", ordinal_aware_loss(0.3)),
}
DENSENET_299_CKPT = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"


def _load_image(path, label, img_size):
    img = tf.io.read_file(path)
    img = tf.io.decode_png(img, channels=3)
    img = tf.image.resize(img, img_size)
    return img, label


def _base_dataset(paths, img_size, batch_size):
    labels = [0] * len(paths)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, l: _load_image(p, l, img_size), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def _view_fns():
    rot_pos = keras.layers.RandomRotation((0.015, 0.015), fill_mode="constant", fill_value=0.0)
    rot_neg = keras.layers.RandomRotation((-0.015, -0.015), fill_mode="constant", fill_value=0.0)
    return {
        "identity": lambda x: x,
        "hflip": lambda x: tf.image.flip_left_right(x),
        "rot_pos5": lambda x: rot_pos(x, training=True),
        "rot_neg5": lambda x: rot_neg(x, training=True),
        "contrast_hi": lambda x: tf.image.adjust_contrast(x, 1.15),
        "contrast_lo": lambda x: tf.image.adjust_contrast(x, 0.85),
    }


def predict_tta_extended(model, paths, img_size, batch_size=64):
    ds = _base_dataset(paths, img_size, batch_size)
    probs = []
    for name, view_fn in _view_fns().items():
        ds_v = ds.map(lambda x, y: (view_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        probs.append(model.predict(ds_v, verbose=0))
    return np.mean(probs, axis=0)


def ensemble_metrics(probs_list, labels):
    ens = np.mean(probs_list, axis=0)
    return metrics_from_probs(labels, ens)


def main():
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")
    test_paths_299, test_labels_299 = train_v9.list_split("test")
    auto_paths_299, auto_labels_299 = train_v9.list_split("auto_test")
    assert test_labels_299 == test_labels and auto_labels_299 == auto_labels

    print("\n===== BEST SINGLE MODEL: densenet201_v9_299px =====")
    model = keras.models.load_model(
        DENSENET_299_CKPT, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    flip_test = train_v9.predict_tta(model, test_paths_299)
    flip_auto = train_v9.predict_tta(model, auto_paths_299)
    ext_test = predict_tta_extended(model, test_paths_299, (299, 299))
    ext_auto = predict_tta_extended(model, auto_paths_299, (299, 299))
    print(f"2-view flip-only  test={metrics_from_probs(test_labels, flip_test)}  auto={metrics_from_probs(auto_labels, flip_auto)}")
    print(f"6-view extended   test={metrics_from_probs(test_labels, ext_test)}  auto={metrics_from_probs(auto_labels, ext_auto)}")
    keras.backend.clear_session()

    print("\n===== ROUND-11 ENSEMBLE: flip-only vs extended TTA =====")
    flip_probs_test, flip_probs_auto = {}, {}
    ext_probs_test, ext_probs_auto = {}, {}

    for name, (ckpt_path, loss_fn) in NN_CHECKPOINTS_224.items():
        custom_objects = {"preprocess_input": keras.applications.densenet.preprocess_input}
        if loss_fn is not None:
            custom_objects["loss_fn"] = loss_fn
        model = keras.models.load_model(ckpt_path, compile=False, safe_mode=False, custom_objects=custom_objects)
        flip_probs_test[name] = predict_tta_flip_224(model, test_paths)
        flip_probs_auto[name] = predict_tta_flip_224(model, auto_paths)
        ext_probs_test[name] = predict_tta_extended(model, test_paths, (224, 224))
        ext_probs_auto[name] = predict_tta_extended(model, auto_paths, (224, 224))
        keras.backend.clear_session()

    model = keras.models.load_model(
        DENSENET_299_CKPT, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    flip_probs_test["densenet201_v9_299px"] = train_v9.predict_tta(model, test_paths_299)
    flip_probs_auto["densenet201_v9_299px"] = train_v9.predict_tta(model, auto_paths_299)
    ext_probs_test["densenet201_v9_299px"] = predict_tta_extended(model, test_paths_299, (299, 299))
    ext_probs_auto["densenet201_v9_299px"] = predict_tta_extended(model, auto_paths_299, (299, 299))
    keras.backend.clear_session()

    # Random forest member is unchanged: no image-space TTA applies to its
    # feature extractor (single deterministic embedding pass), same as round 11.
    extractor = build_densenet_extractor()
    X_train = extract_features(extractor, train_paths)
    X_test = extract_features(extractor, test_paths)
    X_auto = extract_features(extractor, auto_paths)
    rf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf.fit(X_train, np.array(train_labels))
    rf_test = rf.predict_proba(X_test)
    rf_auto = rf.predict_proba(X_auto)
    flip_probs_test["densenet201_v4_random_forest"] = rf_test
    flip_probs_auto["densenet201_v4_random_forest"] = rf_auto
    ext_probs_test["densenet201_v4_random_forest"] = rf_test
    ext_probs_auto["densenet201_v4_random_forest"] = rf_auto
    keras.backend.clear_session()

    names = list(flip_probs_test.keys())
    flip_test_m = ensemble_metrics([flip_probs_test[n] for n in names], test_labels)
    flip_auto_m = ensemble_metrics([flip_probs_auto[n] for n in names], auto_labels)
    ext_test_m = ensemble_metrics([ext_probs_test[n] for n in names], test_labels)
    ext_auto_m = ensemble_metrics([ext_probs_auto[n] for n in names], auto_labels)
    print(f"2-view flip-only ensemble  test={flip_test_m}  auto={flip_auto_m}")
    print(f"6-view extended ensemble   test={ext_test_m}  auto={ext_auto_m}")


if __name__ == "__main__":
    main()
