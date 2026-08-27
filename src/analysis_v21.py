"""Round 21: two things we've never done, both cheap (no training).

(1) Error analysis: where do the round-11 ensemble's errors actually live?
    KL grading's notoriously ambiguous boundary is grade 1 ("doubtful") vs
    grade 2 ("minimal"); if most of the loss is concentrated there, that
    changes what's worth trying next.

(2) Ordinal threshold optimization: every round so far predicts argmax(p).
    For an ordinal target the standard alternative is to collapse the
    softmax to its expected grade E[grade] = sum(p_k * k) -- a single
    continuous severity score -- and then cut it into 5 bins with 4 learned
    thresholds. argmax is a hard-coded, equally-spaced-in-probability-space
    decision rule that ignores ordering; learned cut-points can shift the
    grade 1/2 boundary (and the rare grade-4 boundary) to where it actually
    pays off. Thresholds are fit on the VALIDATION split -- which until now
    has only ever been used for early stopping, never for fitting anything
    -- so test and auto_test both stay honest holdouts.
"""
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, cohen_kappa_score, accuracy_score

from data import list_split as list_split_224
from train_v2 import predict_tta, metrics_from_probs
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
GRADES = np.arange(5.0)


def expected_grade(probs):
    return probs @ GRADES


def apply_thresholds(scores, thresholds):
    return np.searchsorted(np.asarray(thresholds), scores)


def fit_thresholds(scores, labels, metric="qwk", n_grid=200):
    """Coordinate ascent on the 4 cut-points, maximizing `metric` on the
    split this is called with. Starts from the naive midpoints (0.5, 1.5,
    2.5, 3.5) and sweeps each cut-point over a fine grid in turn, keeping
    the ordering constraint t0 < t1 < t2 < t3."""
    def score_of(th):
        pred = apply_thresholds(scores, th)
        if metric == "qwk":
            return cohen_kappa_score(labels, pred, weights="quadratic")
        return accuracy_score(labels, pred)

    th = [0.5, 1.5, 2.5, 3.5]
    best = score_of(th)
    lo, hi = float(scores.min()), float(scores.max())
    for _ in range(6):  # sweeps
        improved = False
        for i in range(4):
            low = lo if i == 0 else th[i - 1] + 1e-3
            high = hi if i == 3 else th[i + 1] - 1e-3
            if high <= low:
                continue
            for cand in np.linspace(low, high, n_grid):
                trial = list(th)
                trial[i] = float(cand)
                s = score_of(trial)
                if s > best + 1e-9:
                    best, th, improved = s, trial, True
        if not improved:
            break
    return th, best


def metrics_from_preds(y_true, y_pred):
    from sklearn.metrics import f1_score
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def main():
    val_paths, val_labels = list_split_224("val")
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")
    val_paths_299, _ = train_v9.list_split("val")
    test_paths_299, _ = train_v9.list_split("test")
    auto_paths_299, _ = train_v9.list_split("auto_test")

    probs = {"val": {}, "test": {}, "auto": {}}

    for name, (ckpt_path, loss_fn) in NN_CHECKPOINTS_224.items():
        custom_objects = {"preprocess_input": keras.applications.densenet.preprocess_input}
        if loss_fn is not None:
            custom_objects["loss_fn"] = loss_fn
        model = keras.models.load_model(ckpt_path, compile=False, safe_mode=False, custom_objects=custom_objects)
        probs["val"][name] = predict_tta(model, val_paths)
        probs["test"][name] = predict_tta(model, test_paths)
        probs["auto"][name] = predict_tta(model, auto_paths)
        keras.backend.clear_session()

    model = keras.models.load_model(
        DENSENET_299_CKPT, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    probs["val"]["densenet201_v9_299px"] = train_v9.predict_tta(model, val_paths_299)
    probs["test"]["densenet201_v9_299px"] = train_v9.predict_tta(model, test_paths_299)
    probs["auto"]["densenet201_v9_299px"] = train_v9.predict_tta(model, auto_paths_299)
    keras.backend.clear_session()

    extractor = build_densenet_extractor()
    X_train = extract_features(extractor, train_paths)
    rf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf.fit(X_train, np.array(train_labels))
    probs["val"]["densenet201_v4_random_forest"] = rf.predict_proba(extract_features(extractor, val_paths))
    probs["test"]["densenet201_v4_random_forest"] = rf.predict_proba(extract_features(extractor, test_paths))
    probs["auto"]["densenet201_v4_random_forest"] = rf.predict_proba(extract_features(extractor, auto_paths))
    keras.backend.clear_session()

    ens = {k: np.mean(list(v.values()), axis=0) for k, v in probs.items()}

    print("\n===== (1) ERROR ANALYSIS: round-11 ensemble, argmax, test split =====")
    y_pred = np.argmax(ens["test"], axis=1)
    print("confusion matrix (rows=true 0..4, cols=pred 0..4):")
    cm = confusion_matrix(test_labels, y_pred)
    print(cm)
    print()
    print(classification_report(test_labels, y_pred, digits=3))

    errs = cm.sum() - np.trace(cm)
    adj = sum(cm[i, j] for i in range(5) for j in range(5) if abs(i - j) == 1)
    far = sum(cm[i, j] for i in range(5) for j in range(5) if abs(i - j) >= 2)
    print(f"total errors: {errs}  adjacent-grade (off-by-1): {adj} ({adj/errs:.1%})  off-by-2+: {far} ({far/errs:.1%})")
    for i in range(5):
        for j in range(5):
            if i != j and cm[i, j] >= 30:
                print(f"  true {i} -> pred {j}: {cm[i, j]}")

    print("\n===== (2) ORDINAL THRESHOLD OPTIMIZATION (cut-points fit on val) =====")
    val_scores = expected_grade(ens["val"])
    test_scores = expected_grade(ens["test"])
    auto_scores = expected_grade(ens["auto"])

    print(f"argmax baseline        test={metrics_from_probs(test_labels, ens['test'])}")
    print(f"argmax baseline        auto={metrics_from_probs(auto_labels, ens['auto'])}")

    naive = [0.5, 1.5, 2.5, 3.5]
    print(f"\nE[grade] + naive cuts  test={metrics_from_preds(test_labels, apply_thresholds(test_scores, naive))}")
    print(f"E[grade] + naive cuts  auto={metrics_from_preds(auto_labels, apply_thresholds(auto_scores, naive))}")

    for metric in ("qwk", "accuracy"):
        th, val_best = fit_thresholds(val_scores, np.array(val_labels), metric=metric)
        print(f"\nfit for {metric}: thresholds={[round(t, 3) for t in th]} (val {metric}={val_best:.4f})")
        print(f"  test={metrics_from_preds(test_labels, apply_thresholds(test_scores, th))}")
        print(f"  auto={metrics_from_preds(auto_labels, apply_thresholds(auto_scores, th))}")


if __name__ == "__main__":
    main()
