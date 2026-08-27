"""Round 30: report performance on BOTH datasets honestly.

Round 29 pooled all 1,455 Gornale images into training, so there was no
held-out Gornale data and no way to state a Gornale accuracy that wasn't
just training accuracy. This holds out a stratified 20% of Gornale (fixed
across seeds, so every model is evaluated on the identical Gornale test set)
and trains on OAI train+val plus the remaining 80%.

Three numbers come out of each model, which is the point:
  - OAI test / auto_test, via the OAI head (comparable to every prior round)
  - Gornale test, via the Gornale head (the dataset's own calibration)
  - Gornale test, via the OAI head (what our OAI-calibrated grader says about
    Gornale images -- directly comparable to round 28's zero-shot 0.318)

The OAI-only control checkpoints from round 29 are also scored on the same
Gornale test split, which isolates how much of any Gornale-side gain comes
from having trained on Gornale at all.
"""
import json
import pathlib
import time

import numpy as np
from tensorflow import keras
from sklearn.model_selection import train_test_split

from models import unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9
import train_v29_pooled as v29
from gornale_v28_crossdataset import list_gornale

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v30"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v30.jsonl"

SEEDS = [0, 1, 2]
GORNALE_TEST_FRAC = 0.20


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def gornale_split():
    paths, labels = list_gornale()
    tr_p, te_p, tr_l, te_l = train_test_split(
        paths, list(labels), test_size=GORNALE_TEST_FRAC, stratify=list(labels), random_state=42)
    return tr_p, tr_l, te_p, te_l


def predict_head(model, paths, head):
    """TTA prediction through one named head of the two-head model."""
    import tensorflow as tf
    n = len(paths)
    ds = v29.make_dataset(paths, [0] * n, [0] * n)
    def run(d):
        p = model.predict(d, verbose=0)
        return p[head] if isinstance(p, dict) else p
    plain = run(ds)
    flip = run(ds.map(lambda x, y: (tf.image.flip_left_right(x), y)))
    return (plain + flip) / 2.0


def main():
    tr_p, tr_l = train_v9.list_split("train")
    va_p, va_l = train_v9.list_split("val")
    oai_paths, oai_labels = tr_p + va_p, tr_l + va_l
    g_tr_p, g_tr_l, g_te_p, g_te_l = gornale_split()
    print(f"OAI train+val: {len(oai_paths)}")
    print(f"Gornale train: {len(g_tr_p)}   Gornale test (held out): {len(g_te_p)}")
    print(f"Gornale test class dist: {dict(zip(*np.unique(g_te_l, return_counts=True)))}")

    paths = oai_paths + g_tr_p
    labels = oai_labels + g_tr_l
    sources = [0] * len(oai_paths) + [1] * len(g_tr_p)

    oai_test_p, oai_test_l = train_v9.list_split("test")
    auto_p, auto_l = train_v9.list_split("auto_test")

    rows = {"oai_test": [], "oai_auto": [], "gor_test_gorhead": [], "gor_test_oaihead": []}
    for seed in SEEDS:
        ckpt_path, train_time, _ = v29.train_one(seed, "pooled_2head", paths, labels, sources)
        # keep round-30 checkpoints separate from round 29's
        new_path = CKPT_DIR / f"densenet201_299px_2head_holdout_seed{seed}.keras"
        pathlib.Path(ckpt_path).rename(new_path)

        model = keras.models.load_model(
            new_path, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        m_oai = metrics_from_probs(oai_test_l, predict_head(model, oai_test_p, "oai"))
        m_auto = metrics_from_probs(auto_l, predict_head(model, auto_p, "oai"))
        m_gor = metrics_from_probs(g_te_l, predict_head(model, g_te_p, "gor"))
        m_gor_oai = metrics_from_probs(g_te_l, predict_head(model, g_te_p, "oai"))
        print(f"\n--- seed={seed} OAI test (oai head)        --- {m_oai}")
        print(f"--- seed={seed} OAI auto_test (oai head)   --- {m_auto}")
        print(f"--- seed={seed} Gornale test (gor head)    --- {m_gor}")
        print(f"--- seed={seed} Gornale test (oai head)    --- {m_gor_oai}")
        for k, v in zip(rows, (m_oai, m_auto, m_gor, m_gor_oai)):
            rows[k].append(v)
        log_result({"model": f"densenet201_v30_2head_seed{seed}", "train_time_sec": round(train_time, 1),
                    "oai_test": m_oai, "oai_auto_test": m_auto,
                    "gornale_test_gorhead": m_gor, "gornale_test_oaihead": m_gor_oai,
                    "checkpoint": str(new_path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        keras.backend.clear_session()

    print("\n\n===== v30 SUMMARY (mean over 3 seeds) =====")
    for k, v in rows.items():
        acc = [m["accuracy"] for m in v]
        qwk = [m["qwk"] for m in v]
        f1 = [m["macro_f1"] for m in v]
        print(f"{k:22s} acc={np.mean(acc):.4f}+/-{np.std(acc):.4f}  "
              f"f1={np.mean(f1):.4f}  qwk={np.mean(qwk):.4f}")

    # How do the OAI-only (no-Gornale) control models do on the same Gornale test set?
    print("\n===== control: round-29 OAI-only models on the same Gornale test split =====")
    ctrl_accs, ctrl_qwks = [], []
    for seed in SEEDS:
        ckpt = RESULTS_DIR / "checkpoints_v29" / f"densenet201_299px_oai_only_nocw_seed{seed}.keras"
        if not ckpt.exists():
            print(f"  missing {ckpt.name}, skipping")
            continue
        model = keras.models.load_model(
            ckpt, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        m = metrics_from_probs(g_te_l, predict_head(model, g_te_p, "oai"))
        print(f"  seed={seed} Gornale test (OAI-only model) --- {m}")
        ctrl_accs.append(m["accuracy"]); ctrl_qwks.append(m["qwk"])
        keras.backend.clear_session()
    if ctrl_accs:
        print(f"  mean acc={np.mean(ctrl_accs):.4f}  mean qwk={np.mean(ctrl_qwks):.4f}")
        log_result({"model": "oai_only_control_on_gornale_test",
                    "acc_mean": float(np.mean(ctrl_accs)), "qwk_mean": float(np.mean(ctrl_qwks))})


if __name__ == "__main__":
    main()
