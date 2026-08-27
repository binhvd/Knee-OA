"""Round 22: per-class prior correction on the round-11 ensemble.

Round 21's error analysis showed the ensemble's dominant failure is grade 1:
recall 0.294, with 139 of 296 grade-1 test images predicted as grade 0 --
that one confusion cell is 8.4% of the test set and over a quarter of all
errors. Training already uses inverse-frequency class weights, but that
evidently doesn't fully undo the bias toward the majority grade at decision
time.

This rescales the ensemble's averaged probabilities by 5 per-class
multipliers, prediction = argmax_k (p_k * w_k), with the multipliers fit on
the VALIDATION split -- until now used only for early stopping, never for
fitting anything -- so test and auto_test both stay honest holdouts. w_0 is
pinned to 1.0 since the rule is invariant to overall scale, leaving 4 free
parameters fit on 826 val images; that is a real (if modest) overfitting
risk, so val and holdout numbers are both reported and the gap between them
is the thing to watch.

Ensemble member probabilities are cached to results/ensemble_probs.npz so
later experiments don't have to recompute them (~2 min of GPU inference).
"""
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, classification_report

from data import list_split as list_split_224
from train_v2 import predict_tta
from train_v5 import ordinal_aware_loss
from train_v7 import build_densenet_extractor, extract_features
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CACHE_PATH = RESULTS_DIR / "ensemble_probs.npz"

NN_CHECKPOINTS_224 = {
    "densenet201_v4_sgd": (RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras", None),
    "densenet201_v5_ordinal": (RESULTS_DIR / "checkpoints_v5" / "densenet201_ordinal.keras", ordinal_aware_loss(0.3)),
    "convnexttiny_v5_ordinal": (RESULTS_DIR / "checkpoints_v5" / "convnexttiny_ordinal.keras", ordinal_aware_loss(0.3)),
}
DENSENET_299_CKPT = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"


def metrics_from_preds(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def objective_value(y_true, y_pred, objective):
    if objective == "accuracy":
        return accuracy_score(y_true, y_pred)
    if objective == "macro_f1":
        return f1_score(y_true, y_pred, average="macro")
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def fit_multipliers(val_probs, val_labels, objective="accuracy", n_grid=60, sweeps=8):
    """Coordinate ascent on 4 free per-class multipliers (w_0 pinned to 1),
    searched in log space over [1/8, 8]."""
    w = np.ones(5)
    best = objective_value(val_labels, np.argmax(val_probs * w, axis=1), objective)
    grid = np.exp(np.linspace(np.log(1 / 8), np.log(8), n_grid))
    for _ in range(sweeps):
        improved = False
        for k in range(1, 5):
            for cand in grid:
                trial = w.copy()
                trial[k] = cand
                s = objective_value(val_labels, np.argmax(val_probs * trial, axis=1), objective)
                if s > best + 1e-9:
                    best, w, improved = s, trial, True
        if not improved:
            break
    return w, best


def compute_probs():
    if CACHE_PATH.exists():
        print(f"loading cached ensemble probabilities from {CACHE_PATH}")
        d = np.load(CACHE_PATH)
        return {s: d[s] for s in ("val", "test", "auto")}, {s: d[f"{s}_labels"] for s in ("val", "test", "auto")}

    val_paths, val_labels = list_split_224("val")
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")
    val_paths_299, _ = train_v9.list_split("val")
    test_paths_299, _ = train_v9.list_split("test")
    auto_paths_299, _ = train_v9.list_split("auto_test")

    per_model = {"val": {}, "test": {}, "auto": {}}
    for name, (ckpt_path, loss_fn) in NN_CHECKPOINTS_224.items():
        custom_objects = {"preprocess_input": keras.applications.densenet.preprocess_input}
        if loss_fn is not None:
            custom_objects["loss_fn"] = loss_fn
        model = keras.models.load_model(ckpt_path, compile=False, safe_mode=False, custom_objects=custom_objects)
        per_model["val"][name] = predict_tta(model, val_paths)
        per_model["test"][name] = predict_tta(model, test_paths)
        per_model["auto"][name] = predict_tta(model, auto_paths)
        keras.backend.clear_session()

    model = keras.models.load_model(
        DENSENET_299_CKPT, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    per_model["val"]["densenet201_v9_299px"] = train_v9.predict_tta(model, val_paths_299)
    per_model["test"]["densenet201_v9_299px"] = train_v9.predict_tta(model, test_paths_299)
    per_model["auto"]["densenet201_v9_299px"] = train_v9.predict_tta(model, auto_paths_299)
    keras.backend.clear_session()

    extractor = build_densenet_extractor()
    X_train = extract_features(extractor, train_paths)
    rf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf.fit(X_train, np.array(train_labels))
    per_model["val"]["densenet201_v4_random_forest"] = rf.predict_proba(extract_features(extractor, val_paths))
    per_model["test"]["densenet201_v4_random_forest"] = rf.predict_proba(extract_features(extractor, test_paths))
    per_model["auto"]["densenet201_v4_random_forest"] = rf.predict_proba(extract_features(extractor, auto_paths))
    keras.backend.clear_session()

    ens = {s: np.mean(list(per_model[s].values()), axis=0) for s in per_model}
    labels = {"val": np.array(val_labels), "test": np.array(test_labels), "auto": np.array(auto_labels)}
    np.savez(CACHE_PATH, **ens, **{f"{s}_labels": labels[s] for s in labels})
    print(f"cached ensemble probabilities to {CACHE_PATH}")
    return ens, labels


def main():
    ens, labels = compute_probs()

    base = {s: np.argmax(ens[s], axis=1) for s in ens}
    print("\n===== BASELINE (round 11, plain argmax) =====")
    for s in ("val", "test", "auto"):
        print(f"{s:5s} {metrics_from_preds(labels[s], base[s])}")

    for objective in ("accuracy", "macro_f1", "qwk"):
        w, val_best = fit_multipliers(ens["val"], labels["val"], objective=objective)
        print(f"\n===== PRIOR CORRECTION fit on val for {objective} =====")
        print(f"multipliers = {np.round(w, 3).tolist()}  (val {objective} = {val_best:.4f})")
        for s in ("val", "test", "auto"):
            pred = np.argmax(ens[s] * w, axis=1)
            print(f"{s:5s} {metrics_from_preds(labels[s], pred)}")

    # detailed view for the accuracy-fitted correction on test
    w, _ = fit_multipliers(ens["val"], labels["val"], objective="accuracy")
    pred = np.argmax(ens["test"] * w, axis=1)
    print("\n===== TEST CONFUSION, accuracy-fitted prior correction =====")
    print(confusion_matrix(labels["test"], pred))
    print(classification_report(labels["test"], pred, digits=3))


if __name__ == "__main__":
    main()
