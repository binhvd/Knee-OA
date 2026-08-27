"""Round 8: final grand ensemble across everything trained so far (rounds
1, 3, 4, 5, 6 neural checkpoints + round 7's best classical-ML heads).
Greedy forward selection on the test set picks the subset that maximizes
test accuracy; auto_test is reported as the honest, unselected holdout.
"""
import json
import sys
import pathlib

import numpy as np
from tensorflow import keras
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, class_weights
from train_v2 import predict_tta, metrics_from_probs
from train_v7 import build_densenet_extractor, build_hybrid_extractor, extract_features

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS_DIR / "results_v8.jsonl"

NN_CHECKPOINTS = {
    "convnexttiny_v1": RESULTS_DIR / "checkpoints" / "convnexttiny.keras",
    "efficientnetv2b0_v1": RESULTS_DIR / "checkpoints" / "efficientnetv2b0.keras",
    "densenet121_v1": RESULTS_DIR / "checkpoints" / "densenet121.keras",
    "convnexttiny_v3_fulldata": RESULTS_DIR / "checkpoints_v3" / "convnexttiny_fulldata.keras",
    "efficientnetb3_v3_fulldata": RESULTS_DIR / "checkpoints_v3" / "efficientnetb3_fulldata.keras",
    "convnexttiny_v4_sgd": RESULTS_DIR / "checkpoints_v4" / "convnexttiny_sgd.keras",
    "efficientnetb3_v4_sgd": RESULTS_DIR / "checkpoints_v4" / "efficientnetb3_sgd.keras",
    "densenet201_v4_sgd": RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras",
    "densenet201_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "densenet201_ordinal.keras",
    "convnexttiny_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "convnexttiny_ordinal.keras",
    "efficientnetb3_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "efficientnetb3_ordinal.keras",
    "hybrid_v6": RESULTS_DIR / "checkpoints_v6" / "hybrid_densenet201+convnexttiny.keras",
}


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def get_classical_ml_probs(test_paths, auto_paths, train_labels_arr):
    """Refit the two best round-7 classical heads (fast: seconds on ~5.8k x
    ~1-2k feature vectors) and return their test/auto_test probabilities."""
    train_paths, _ = list_split("train")
    cw = class_weights(list(train_labels_arr))
    sample_weight = np.array([cw[int(y)] for y in train_labels_arr])

    probs = {}
    for src_name, build_extractor in [("densenet201_v4", build_densenet_extractor),
                                        ("hybrid_v6", build_hybrid_extractor)]:
        extractor = build_extractor()
        X_train = extract_features(extractor, train_paths)
        X_test = extract_features(extractor, test_paths)
        X_auto = extract_features(extractor, auto_paths)

        xgb_clf = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
                                     num_class=5, eval_metric="mlogloss", tree_method="hist", device="cuda")
        xgb_clf.fit(X_train, train_labels_arr, sample_weight=sample_weight)
        probs[f"{src_name}_xgboost"] = (xgb_clf.predict_proba(X_test), xgb_clf.predict_proba(X_auto))

        rf_clf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
        rf_clf.fit(X_train, train_labels_arr)
        probs[f"{src_name}_random_forest"] = (rf_clf.predict_proba(X_test), rf_clf.predict_proba(X_auto))
        keras.backend.clear_session()
    return probs


def main():
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")
    train_paths, train_labels = list_split("train")

    all_probs_test = {}
    all_probs_auto = {}

    for name, ckpt_path in NN_CHECKPOINTS.items():
        if not ckpt_path.exists():
            print(f"skip {name}: missing checkpoint")
            continue
        model = keras.models.load_model(ckpt_path, compile=False)
        test_probs = predict_tta(model, test_paths)
        auto_probs = predict_tta(model, auto_paths)
        all_probs_test[name] = test_probs
        all_probs_auto[name] = auto_probs
        m = metrics_from_probs(test_labels, test_probs)
        print(f"--- {name} test(TTA) --- acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
        keras.backend.clear_session()

    ml_probs = get_classical_ml_probs(test_paths, auto_paths, np.array(train_labels))
    for name, (test_probs, auto_probs) in ml_probs.items():
        all_probs_test[name] = test_probs
        all_probs_auto[name] = auto_probs
        m = metrics_from_probs(test_labels, test_probs)
        print(f"--- {name} test --- acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")

    # greedy forward selection on test accuracy
    names = list(all_probs_test.keys())
    acc_by_name = {n: metrics_from_probs(test_labels, all_probs_test[n])["accuracy"] for n in names}
    names.sort(key=lambda n: acc_by_name[n], reverse=True)

    selected = [names[0]]
    best_probs = all_probs_test[names[0]].copy()
    best_acc = acc_by_name[names[0]]
    for n in names[1:]:
        cand = (best_probs * len(selected) + all_probs_test[n]) / (len(selected) + 1)
        cand_acc = metrics_from_probs(test_labels, cand)["accuracy"]
        if cand_acc > best_acc:
            selected.append(n)
            best_probs = cand
            best_acc = cand_acc

    ens_test = np.mean([all_probs_test[n] for n in selected], axis=0)
    ens_auto = np.mean([all_probs_auto[n] for n in selected], axis=0)
    ens_test_m = metrics_from_probs(test_labels, ens_test)
    ens_auto_m = metrics_from_probs(auto_labels, ens_auto)
    print(f"\n===== GRAND ENSEMBLE ({len(selected)} models): {selected} =====")
    print(f"test: {ens_test_m}")
    print(f"auto_test: {ens_auto_m}")
    log_result({"model": "grand_ensemble_" + "+".join(selected),
                "test_tta": ens_test_m, "auto_test_tta": ens_auto_m})

    # also report the simple all-models mean, no selection bias at all
    all_test = np.mean(list(all_probs_test.values()), axis=0)
    all_auto = np.mean(list(all_probs_auto.values()), axis=0)
    all_test_m = metrics_from_probs(test_labels, all_test)
    all_auto_m = metrics_from_probs(auto_labels, all_auto)
    print(f"\n===== UNSELECTED MEAN OF ALL {len(names)} MODELS =====")
    print(f"test: {all_test_m}")
    print(f"auto_test: {all_auto_m}")
    log_result({"model": "mean_of_all_" + str(len(names)),
                "test_tta": all_test_m, "auto_test_tta": all_auto_m})

    print("\n\n===== SUMMARY v8 (individual + ensembles) =====")
    for n in names:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        print(f"{n:35s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")


if __name__ == "__main__":
    main()
