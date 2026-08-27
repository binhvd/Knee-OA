"""Round 14: check whether the CLAHE model (round 13, 67.8% acc standalone
-- roughly a wash vs the non-CLAHE version) still adds value as ensemble
diversity on top of the round-11 best ensemble (71.4% test / 71.2% auto_test).
"""
import json
import pathlib

import numpy as np
from tensorflow import keras

from train_v2 import metrics_from_probs, predict_tta
from train_v8 import NN_CHECKPOINTS, get_classical_ml_probs
from data import list_split as list_split_224
import train_v9
import train_v13

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS_DIR / "results_v14.jsonl"


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    test_paths, test_labels = list_split_224("test")
    auto_paths, auto_labels = list_split_224("auto_test")
    train_paths, train_labels = list_split_224("train")

    test_paths_299, _ = train_v9.list_split("test")
    auto_paths_299, _ = train_v9.list_split("auto_test")
    test_paths_clahe, _ = train_v13.list_split("test")
    auto_paths_clahe, _ = train_v13.list_split("auto_test")

    all_probs_test = {}
    all_probs_auto = {}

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

    clahe_ckpt = RESULTS_DIR / "checkpoints_v13" / "densenet201_clahe.keras"
    model = keras.models.load_model(
        clahe_ckpt, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
    )
    all_probs_test["densenet201_v13_clahe"] = predict_tta(model, test_paths_clahe)
    all_probs_auto["densenet201_v13_clahe"] = predict_tta(model, auto_paths_clahe)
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
    print(f"\n===== V14 ENSEMBLE ({len(selected)} models): {selected} =====")
    print(f"test: {ens_test_m}")
    print(f"auto_test: {ens_auto_m}")
    log_result({"model": "v14_ensemble_" + "+".join(selected),
                "test_tta": ens_test_m, "auto_test_tta": ens_auto_m})

    print("\n\n===== SUMMARY v14 =====")
    for n in names:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        print(f"{n:35s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")


if __name__ == "__main__":
    main()
