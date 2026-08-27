"""Follow-up to the round-11 ablation: is ConvNeXtTiny the best ConvNeXt
member for the ensemble, or would ConvNeXtSmall (round 17, same SGD+ordinal
recipe, already trained) do better -- either as a straight swap or as an
additional 6th member?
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

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

NN_CHECKPOINTS = {
    "densenet201_v4_sgd": RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras",
    "densenet201_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "densenet201_ordinal.keras",
    "convnexttiny_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "convnexttiny_ordinal.keras",
    "convnextsmall_v17_ordinal": RESULTS_DIR / "checkpoints_v5" / "convnextsmall_ordinal.keras",
}
DENSENET_299_CKPT = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"


def ensemble_metrics(names, probs_by_name, labels):
    ens = np.mean([probs_by_name[n] for n in names], axis=0)
    return metrics_from_probs(labels, ens)


def main():
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")

    test_paths_299, test_labels_299 = train_v9.list_split("test")
    auto_paths_299, auto_labels_299 = train_v9.list_split("auto_test")
    assert test_labels_299 == test_labels and auto_labels_299 == auto_labels

    all_probs_test = {}
    all_probs_auto = {}

    for name, ckpt_path in NN_CHECKPOINTS.items():
        model = keras.models.load_model(
            ckpt_path, compile=False, safe_mode=False,
            custom_objects={"loss_fn": ordinal_aware_loss(0.3)},
        )
        all_probs_test[name] = predict_tta(model, test_paths)
        all_probs_auto[name] = predict_tta(model, auto_paths)
        keras.backend.clear_session()

    model = keras.models.load_model(
        DENSENET_299_CKPT, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    all_probs_test["densenet201_v9_299px"] = train_v9.predict_tta(model, test_paths_299)
    all_probs_auto["densenet201_v9_299px"] = train_v9.predict_tta(model, auto_paths_299)
    keras.backend.clear_session()

    extractor = build_densenet_extractor()
    X_train = extract_features(extractor, train_paths)
    X_test = extract_features(extractor, test_paths)
    X_auto = extract_features(extractor, auto_paths)
    rf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf.fit(X_train, np.array(train_labels))
    all_probs_test["densenet201_v4_random_forest"] = rf.predict_proba(X_test)
    all_probs_auto["densenet201_v4_random_forest"] = rf.predict_proba(X_auto)
    keras.backend.clear_session()

    print("\n===== STANDALONE (this run's TTA, for sanity check) =====")
    for n in ["convnexttiny_v5_ordinal", "convnextsmall_v17_ordinal"]:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        am = metrics_from_probs(auto_labels, all_probs_auto[n])
        print(f"{n:28s} test acc={m['accuracy']:.4f} qwk={m['qwk']:.4f}  auto acc={am['accuracy']:.4f} qwk={am['qwk']:.4f}")

    base5 = ["densenet201_v9_299px", "densenet201_v4_random_forest", "densenet201_v4_sgd", "densenet201_v5_ordinal"]

    variants = {
        "baseline_with_tiny (round 11)": base5 + ["convnexttiny_v5_ordinal"],
        "swap_tiny_for_small": base5 + ["convnextsmall_v17_ordinal"],
        "add_small_as_6th (keep both)": base5 + ["convnexttiny_v5_ordinal", "convnextsmall_v17_ordinal"],
    }

    print("\n===== ENSEMBLE VARIANTS =====")
    for label, members in variants.items():
        test_m = ensemble_metrics(members, all_probs_test, test_labels)
        auto_m = ensemble_metrics(members, all_probs_auto, auto_labels)
        print(f"{label:32s} [{len(members)}] test acc={test_m['accuracy']:.4f} qwk={test_m['qwk']:.4f}  "
              f"auto acc={auto_m['accuracy']:.4f} qwk={auto_m['qwk']:.4f}")


if __name__ == "__main__":
    main()
