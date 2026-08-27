"""Round 26: final combination check. Rounds 24 and 25 both beat the
long-standing round-11 ensemble, and they exploit the same previously
untapped resource (the val split's 826 images) in two different ways: round
24 by cross-validating over pooled train+val, round 25 by training on all of
it with no held-out split. This evaluates them individually and combined,
against the round-11 incumbent, on both holdouts.
"""
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report, confusion_matrix

import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
V11_CACHE = RESULTS_DIR / "ensemble_probs.npz"
CV_CACHE = RESULTS_DIR / "cv_ensemble_probs.npz"
V25_CACHE = RESULTS_DIR / "trainval_probs.npz"
V25_SEEDS = [0, 1, 2]


def metrics(y_true, probs):
    y_pred = np.argmax(probs, axis=1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def v25_probs(test_paths, auto_paths):
    if V25_CACHE.exists():
        d = np.load(V25_CACHE)
        return {"test": d["test"], "auto": d["auto"]}
    per_seed = {"test": [], "auto": []}
    for seed in V25_SEEDS:
        ckpt = RESULTS_DIR / "checkpoints_v25" / f"densenet201_299px_trainval_seed{seed}.keras"
        model = keras.models.load_model(
            ckpt, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        per_seed["test"].append(train_v9.predict_tta(model, test_paths))
        per_seed["auto"].append(train_v9.predict_tta(model, auto_paths))
        keras.backend.clear_session()
    out = {s: np.mean(per_seed[s], axis=0) for s in per_seed}
    np.savez(V25_CACHE, **out)
    return out


def main():
    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")
    labels = {"test": np.array(test_labels), "auto": np.array(auto_labels)}

    v11 = np.load(V11_CACHE)
    cv = np.load(CV_CACHE)
    v11p = {"test": v11["test"], "auto": v11["auto"]}
    cvp = {"test": cv["test"], "auto": cv["auto"]}
    v25p = v25_probs(test_paths, auto_paths)

    variants = {
        "round 11 (incumbent, 5 mixed models)": v11p,
        "round 24 (5-fold CV)": cvp,
        "round 25 (3-seed train+val bag)": v25p,
        "round 24 + 25": {s: (cvp[s] + v25p[s]) / 2 for s in ("test", "auto")},
        "round 11 + 24": {s: (v11p[s] + cvp[s]) / 2 for s in ("test", "auto")},
        "round 11 + 24 + 25": {s: (v11p[s] + cvp[s] + v25p[s]) / 3 for s in ("test", "auto")},
    }

    print(f"\n{'variant':38s} | {'test acc':>8s} {'test f1':>8s} {'test qwk':>8s} | {'auto acc':>8s} {'auto f1':>8s} {'auto qwk':>8s}")
    print("-" * 110)
    for label, p in variants.items():
        t = metrics(labels["test"], p["test"])
        a = metrics(labels["auto"], p["auto"])
        print(f"{label:38s} | {t['accuracy']:8.4f} {t['macro_f1']:8.4f} {t['qwk']:8.4f} | "
              f"{a['accuracy']:8.4f} {a['macro_f1']:8.4f} {a['qwk']:8.4f}")

    best_name = "round 24 + 25"
    print(f"\n===== per-class detail, {best_name}, test =====")
    pred = np.argmax(variants[best_name]["test"], axis=1)
    print(confusion_matrix(labels["test"], pred))
    print(classification_report(labels["test"], pred, digits=3))


if __name__ == "__main__":
    main()
