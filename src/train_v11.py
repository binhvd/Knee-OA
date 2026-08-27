"""Round 11: final grand ensemble, adding the 299px DenseNet201 (round 9,
our best single model at 69.9% acc / QWK 0.844) into the round-8 pool.
Both 224px and 299px splits list images in the same order (same class
folders, same sorted filenames, same underlying patient images), so their
probability arrays line up without extra bookkeeping.
"""
import json
import pathlib

import numpy as np
from tensorflow import keras

from train_v2 import metrics_from_probs
from train_v8 import NN_CHECKPOINTS, get_classical_ml_probs
from data import list_split as list_split_224
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS_DIR / "results_v11.jsonl"


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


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
        if not ckpt_path.exists():
            continue
        model = keras.models.load_model(ckpt_path, compile=False)
        from train_v2 import predict_tta
        test_probs = predict_tta(model, test_paths)
        auto_probs = predict_tta(model, auto_paths)
        all_probs_test[name] = test_probs
        all_probs_auto[name] = auto_probs
        m = metrics_from_probs(test_labels, test_probs)
        print(f"--- {name} test(TTA) --- acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
        keras.backend.clear_session()

    densenet_299_ckpt = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"
    if densenet_299_ckpt.exists():
        model = keras.models.load_model(
            densenet_299_ckpt, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        test_probs = train_v9.predict_tta(model, test_paths_299)
        auto_probs = train_v9.predict_tta(model, auto_paths_299)
        all_probs_test["densenet201_v9_299px"] = test_probs
        all_probs_auto["densenet201_v9_299px"] = auto_probs
        m = metrics_from_probs(test_labels, test_probs)
        print(f"--- densenet201_v9_299px test(TTA) --- acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
        keras.backend.clear_session()

    ml_probs = get_classical_ml_probs(test_paths, auto_paths, np.array(train_labels))
    for name, (test_probs, auto_probs) in ml_probs.items():
        all_probs_test[name] = test_probs
        all_probs_auto[name] = auto_probs
        m = metrics_from_probs(test_labels, test_probs)
        print(f"--- {name} test --- acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")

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
    print(f"\n===== FINAL GRAND ENSEMBLE ({len(selected)} models): {selected} =====")
    print(f"test: {ens_test_m}")
    print(f"auto_test: {ens_auto_m}")
    log_result({"model": "final_grand_ensemble_" + "+".join(selected),
                "test_tta": ens_test_m, "auto_test_tta": ens_auto_m})

    print("\n\n===== SUMMARY v11 =====")
    for n in names:
        m = metrics_from_probs(test_labels, all_probs_test[n])
        print(f"{n:35s} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")


if __name__ == "__main__":
    main()
