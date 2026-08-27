"""Follow-up to round 20: does swapping the 5-seed bag of densenet201_299px
in for the single densenet201_v9_299px checkpoint improve the round-11
ensemble (or hurt it by smoothing away exactly the per-seed quirks that
made the original run's errors complementary to the other 4 members)?
"""
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier

from data import list_split as list_split_224
from train_v2 import predict_tta, metrics_from_probs
from train_v5 import ordinal_aware_loss
from train_v7 import build_densenet_extractor, extract_features
import train_v9
import train_v20_bagging as v20

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

NN_CHECKPOINTS_224 = {
    "densenet201_v4_sgd": (RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras", None),
    "densenet201_v5_ordinal": (RESULTS_DIR / "checkpoints_v5" / "densenet201_ordinal.keras", ordinal_aware_loss(0.3)),
    "convnexttiny_v5_ordinal": (RESULTS_DIR / "checkpoints_v5" / "convnexttiny_ordinal.keras", ordinal_aware_loss(0.3)),
}
DENSENET_299_CKPT = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"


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

    probs_test = {}
    probs_auto = {}

    for name, (ckpt_path, loss_fn) in NN_CHECKPOINTS_224.items():
        custom_objects = {"preprocess_input": keras.applications.densenet.preprocess_input}
        if loss_fn is not None:
            custom_objects["loss_fn"] = loss_fn
        model = keras.models.load_model(ckpt_path, compile=False, safe_mode=False, custom_objects=custom_objects)
        probs_test[name] = predict_tta(model, test_paths)
        probs_auto[name] = predict_tta(model, auto_paths)
        keras.backend.clear_session()

    extractor = build_densenet_extractor()
    X_train = extract_features(extractor, train_paths)
    X_test = extract_features(extractor, test_paths)
    X_auto = extract_features(extractor, auto_paths)
    rf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf.fit(X_train, np.array(train_labels))
    probs_test["densenet201_v4_random_forest"] = rf.predict_proba(X_test)
    probs_auto["densenet201_v4_random_forest"] = rf.predict_proba(X_auto)
    keras.backend.clear_session()

    # original single round-9 checkpoint
    model = keras.models.load_model(
        DENSENET_299_CKPT, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    probs_test["densenet201_v9_299px_original"] = train_v9.predict_tta(model, test_paths_299)
    probs_auto["densenet201_v9_299px_original"] = train_v9.predict_tta(model, auto_paths_299)
    keras.backend.clear_session()

    # 5-seed bag
    seed_test_probs, seed_auto_probs = [], []
    for seed in v20.SEEDS:
        ckpt = RESULTS_DIR / "checkpoints_v20" / f"densenet201_299px_seed{seed}.keras"
        model = keras.models.load_model(
            ckpt, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        seed_test_probs.append(train_v9.predict_tta(model, test_paths_299))
        seed_auto_probs.append(train_v9.predict_tta(model, auto_paths_299))
        keras.backend.clear_session()
    probs_test["densenet201_v20_5seed_bag"] = np.mean(seed_test_probs, axis=0)
    probs_auto["densenet201_v20_5seed_bag"] = np.mean(seed_auto_probs, axis=0)

    base4 = ["densenet201_v4_random_forest", "densenet201_v4_sgd", "densenet201_v5_ordinal", "convnexttiny_v5_ordinal"]

    variants = {
        "baseline_original_299px (round 11)": base4 + ["densenet201_v9_299px_original"],
        "swap_for_5seed_bag": base4 + ["densenet201_v20_5seed_bag"],
        "add_bag_as_6th (keep both)": base4 + ["densenet201_v9_299px_original", "densenet201_v20_5seed_bag"],
    }

    print("\n===== ENSEMBLE VARIANTS =====")
    for label, members in variants.items():
        test_m = ensemble_metrics([probs_test[n] for n in members], test_labels)
        auto_m = ensemble_metrics([probs_auto[n] for n in members], auto_labels)
        print(f"{label:38s} [{len(members)}] test acc={test_m['accuracy']:.4f} qwk={test_m['qwk']:.4f}  "
              f"auto acc={auto_m['accuracy']:.4f} qwk={auto_m['qwk']:.4f}")


if __name__ == "__main__":
    main()
