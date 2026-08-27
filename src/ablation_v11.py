"""Ablation study on the round-11 grand ensemble (71.4% test acc / 0.851 QWK):
for each of the 5 members, how much does it actually contribute? We compute
each model's standalone TTA probabilities once, then evaluate every subset
(leave-one-out, single models, and all 31 non-empty subsets) by simple
averaging, exactly like round 11's combination rule. This tells us whether
any member can be dropped without hurting -- or even while improving --
test/auto_test accuracy.
"""
import itertools
import json
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier

from data import list_split as list_split_224
from train_v2 import predict_tta, metrics_from_probs
from train_v7 import build_densenet_extractor, extract_features
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS_DIR / "results_ablation_v11.jsonl"

NN_CHECKPOINTS = {
    "densenet201_v4_sgd": RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras",
    "densenet201_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "densenet201_ordinal.keras",
    "convnexttiny_v5_ordinal": RESULTS_DIR / "checkpoints_v5" / "convnexttiny_ordinal.keras",
}
DENSENET_299_CKPT = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"

MEMBERS = ["densenet201_v9_299px", "densenet201_v4_random_forest",
           "densenet201_v4_sgd", "densenet201_v5_ordinal", "convnexttiny_v5_ordinal"]


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def ensemble_metrics(names, probs_by_name, labels):
    ens = np.mean([probs_by_name[n] for n in names], axis=0)
    return metrics_from_probs(labels, ens)


def main():
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")

    test_paths_299, test_labels_299 = train_v9.list_split("test")
    auto_paths_299, auto_labels_299 = train_v9.list_split("auto_test")
    assert test_labels_299 == test_labels and auto_labels_299 == auto_labels, "224px/299px split order mismatch"

    all_probs_test = {}
    all_probs_auto = {}

    for name, ckpt_path in NN_CHECKPOINTS.items():
        model = keras.models.load_model(ckpt_path, compile=False, safe_mode=False)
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

    assert set(all_probs_test) == set(MEMBERS)

    print("\n===== INDIVIDUAL MODELS =====")
    single = {}
    for n in MEMBERS:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        single[n] = m
        print(f"{n:32s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
        log_result({"kind": "single", "model": n, "test_tta": m,
                    "auto_test_tta": metrics_from_probs(auto_labels, all_probs_auto[n])})

    full_test_m = ensemble_metrics(MEMBERS, all_probs_test, test_labels)
    full_auto_m = ensemble_metrics(MEMBERS, all_probs_auto, auto_labels)
    print(f"\n===== FULL 5-MODEL ENSEMBLE =====\ntest: {full_test_m}\nauto_test: {full_auto_m}")
    log_result({"kind": "full", "model": "+".join(MEMBERS), "test_tta": full_test_m, "auto_test_tta": full_auto_m})

    print("\n===== LEAVE-ONE-OUT =====")
    for dropped in MEMBERS:
        remaining = [n for n in MEMBERS if n != dropped]
        test_m = ensemble_metrics(remaining, all_probs_test, test_labels)
        auto_m = ensemble_metrics(remaining, all_probs_auto, auto_labels)
        d_acc = test_m["accuracy"] - full_test_m["accuracy"]
        d_qwk = test_m["qwk"] - full_test_m["qwk"]
        d_auto_acc = auto_m["accuracy"] - full_auto_m["accuracy"]
        print(f"drop {dropped:32s} test acc={test_m['accuracy']:.4f} (d={d_acc:+.4f}) "
              f"qwk={test_m['qwk']:.4f} (d={d_qwk:+.4f})  auto acc={auto_m['accuracy']:.4f} (d={d_auto_acc:+.4f})")
        log_result({"kind": "leave_one_out", "dropped": dropped, "model": "+".join(remaining),
                    "test_tta": test_m, "auto_test_tta": auto_m,
                    "delta_test_acc": d_acc, "delta_test_qwk": d_qwk, "delta_auto_acc": d_auto_acc})

    print("\n===== ALL 31 NON-EMPTY SUBSETS (sorted by test accuracy) =====")
    subset_rows = []
    for r in range(1, len(MEMBERS) + 1):
        for combo in itertools.combinations(MEMBERS, r):
            test_m = ensemble_metrics(combo, all_probs_test, test_labels)
            auto_m = ensemble_metrics(combo, all_probs_auto, auto_labels)
            subset_rows.append((combo, test_m, auto_m))
            log_result({"kind": "subset", "model": "+".join(combo), "n_models": len(combo),
                        "test_tta": test_m, "auto_test_tta": auto_m})

    subset_rows.sort(key=lambda row: row[1]["accuracy"], reverse=True)
    for combo, test_m, auto_m in subset_rows[:10]:
        print(f"[{len(combo)}] {'+'.join(combo):90s} test acc={test_m['accuracy']:.4f} qwk={test_m['qwk']:.4f}  "
              f"auto acc={auto_m['accuracy']:.4f} qwk={auto_m['qwk']:.4f}")

    print("\n===== SMALLEST SUBSET MATCHING OR BEATING THE FULL 5-MODEL ENSEMBLE ON BOTH test AND auto_test =====")
    matching = [row for row in subset_rows
                if row[1]["accuracy"] >= full_test_m["accuracy"] and row[2]["accuracy"] >= full_auto_m["accuracy"]]
    matching.sort(key=lambda row: (len(row[0]), -row[1]["accuracy"]))
    if matching:
        combo, test_m, auto_m = matching[0]
        print(f"[{len(combo)}] {'+'.join(combo)}")
        print(f"test: {test_m}\nauto_test: {auto_m}")
    else:
        print("none -- every subset underperforms the full ensemble on at least one split")


if __name__ == "__main__":
    main()
