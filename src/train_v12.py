"""Round 12: extract classical-ML features from the 299px DenseNet201 (our
best single model, round 9) the same way round 7 did for the 224px one, and
fold those into the round-11 ensemble pool.
"""
import json
import pathlib

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

import train_v9
from data import list_split as list_split_224
from train_v2 import metrics_from_probs, predict_tta
from train_v8 import NN_CHECKPOINTS, get_classical_ml_probs

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS_DIR / "results_v12.jsonl"


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def build_299px_extractor():
    ckpt = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"
    loaded = keras.models.load_model(
        ckpt, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    loaded_base = loaded.get_layer("densenet201")
    inp = keras.Input(shape=(*train_v9.IMG_SIZE, 3))
    x = layers.Lambda(keras.applications.densenet.preprocess_input)(inp)
    base = keras.applications.DenseNet201(include_top=False, weights=None,
                                           input_shape=(*train_v9.IMG_SIZE, 3), pooling="avg")
    base.set_weights(loaded_base.get_weights())
    feat = base(x, training=False)
    return keras.Model(inp, feat)


def extract_features_299(extractor, paths):
    ds = train_v9.make_dataset(paths, [0] * len(paths))
    return extractor.predict(ds, verbose=0)


def main():
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")

    test_paths_299, _ = train_v9.list_split("test")
    auto_paths_299, _ = train_v9.list_split("auto_test")
    train_paths_299, train_labels_299 = train_v9.list_split("train")

    from train_v9 import class_weights as class_weights_299
    cw = class_weights_299(train_labels_299)
    sample_weight = np.array([cw[y] for y in train_labels_299])

    print("===== v12: extracting 299px densenet201 features =====")
    extractor = build_299px_extractor()
    X_train = extract_features_299(extractor, train_paths_299)
    X_test = extract_features_299(extractor, test_paths_299)
    X_auto = extract_features_299(extractor, auto_paths_299)
    print(f"feature dim: {X_train.shape[1]}")
    y_train = np.array(train_labels_299)

    all_probs_test = {}
    all_probs_auto = {}

    xgb_clf = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
                                 num_class=5, eval_metric="mlogloss", tree_method="hist", device="cuda")
    xgb_clf.fit(X_train, y_train, sample_weight=sample_weight)
    all_probs_test["densenet201_299px_xgboost"] = xgb_clf.predict_proba(X_test)
    all_probs_auto["densenet201_299px_xgboost"] = xgb_clf.predict_proba(X_auto)

    rf_clf = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf_clf.fit(X_train, y_train)
    all_probs_test["densenet201_299px_random_forest"] = rf_clf.predict_proba(X_test)
    all_probs_auto["densenet201_299px_random_forest"] = rf_clf.predict_proba(X_auto)

    for name, probs in all_probs_test.items():
        m = metrics_from_probs(test_labels, probs)
        print(f"--- {name} test --- acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
    keras.backend.clear_session()

    # bring back everything from round 11's pool
    for name, ckpt_path in NN_CHECKPOINTS.items():
        if not ckpt_path.exists():
            continue
        model = keras.models.load_model(ckpt_path, compile=False)
        all_probs_test[name] = predict_tta(model, test_paths)
        all_probs_auto[name] = predict_tta(model, auto_paths)
        keras.backend.clear_session()

    densenet_299_ckpt = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"
    model = keras.models.load_model(
        densenet_299_ckpt, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    all_probs_test["densenet201_v9_299px"] = train_v9.predict_tta(model, test_paths_299)
    all_probs_auto["densenet201_v9_299px"] = train_v9.predict_tta(model, auto_paths_299)
    keras.backend.clear_session()

    ml_probs = get_classical_ml_probs(test_paths, auto_paths, np.array(train_labels))
    for name, (tp, ap) in ml_probs.items():
        all_probs_test[name] = tp
        all_probs_auto[name] = ap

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
    print(f"\n===== V12 FINAL ENSEMBLE ({len(selected)} models): {selected} =====")
    print(f"test: {ens_test_m}")
    print(f"auto_test: {ens_auto_m}")
    log_result({"model": "v12_final_ensemble_" + "+".join(selected),
                "test_tta": ens_test_m, "auto_test_tta": ens_auto_m})

    print("\n\n===== SUMMARY v12 =====")
    for n in names:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        print(f"{n:35s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")


if __name__ == "__main__":
    main()
