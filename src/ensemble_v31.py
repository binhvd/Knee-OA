"""Round 31: cross-configuration ensemble of everything strong we have.

Config diversity has consistently beaten seed diversity in this project:
round 20's 5-seed bag (same data, same recipe, different seeds) failed to
help, while round 24's 5-fold CV (different data per member) worked. We now
have four *differently-trained* families of 299px DenseNet201 models, which
is a stronger diversity axis than either:

  v24  5 CV folds        -- class weighting ON,  each fold a different 4/5 of train+val
  v25  3 train+val seeds -- class weighting ON,  all of train+val, no early stopping
  v29  3 nocw seeds      -- class weighting OFF, all of train+val
  v30  3 two-head seeds  -- class weighting OFF, backbone also saw Gornale (OAI head only)

Critically, members are combined by UNIFORM averaging over pre-specified
groups, not by greedy forward selection. Round 11 selected its members on the
test set, which inflated its test numbers; and we can no longer select
honestly anyway, because every model here trained on train+val, so no clean
selection split remains (and auto_test shares all its patients with test).
Uniform averaging needs no selection data, so nothing is fit to the holdout.

Per-model probabilities are cached to results/v31_member_probs.npz.
"""
import itertools
import json
import pathlib

import numpy as np
from tensorflow import keras

from train_v2 import metrics_from_probs
import train_v9
import train_v29_pooled as v29

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CACHE = RESULTS_DIR / "v31_member_probs.npz"
RESULTS_PATH = RESULTS_DIR / "results_v31.jsonl"

FAMILIES = {
    "v24_cv": [RESULTS_DIR / "checkpoints_v24" / f"densenet201_299px_fold{f}.keras" for f in range(5)],
    "v25_trainval": [RESULTS_DIR / "checkpoints_v25" / f"densenet201_299px_trainval_seed{s}.keras" for s in range(3)],
    "v29_nocw": [RESULTS_DIR / "checkpoints_v29" / f"densenet201_299px_oai_only_nocw_seed{s}.keras" for s in range(3)],
    "v30_2head": [RESULTS_DIR / "checkpoints_v30" / f"densenet201_299px_2head_holdout_seed{s}.keras" for s in range(3)],
}


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def compute_members(test_paths, auto_paths):
    if CACHE.exists():
        print(f"loading cached member probabilities from {CACHE}")
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}

    out = {}
    for fam, ckpts in FAMILIES.items():
        for i, ckpt in enumerate(ckpts):
            if not ckpt.exists():
                print(f"  missing {ckpt.name}, skipping")
                continue
            model = keras.models.load_model(
                ckpt, compile=False, safe_mode=False,
                custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
            )
            two_head = (fam == "v30_2head")
            out[f"{fam}_{i}_test"] = v29.predict_tta(model, test_paths, two_head)
            out[f"{fam}_{i}_auto"] = v29.predict_tta(model, auto_paths, two_head)
            keras.backend.clear_session()
            print(f"  computed {fam}_{i}")
    np.savez(CACHE, **out)
    return out


def main():
    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")
    probs = compute_members(test_paths, auto_paths)

    def members(fam):
        idx = sorted({int(k.split("_")[-2]) for k in probs if k.startswith(fam) and k.endswith("_test")})
        return [(probs[f"{fam}_{i}_test"], probs[f"{fam}_{i}_auto"]) for i in idx]

    fam_members = {f: members(f) for f in FAMILIES}
    for f, m in fam_members.items():
        print(f"{f}: {len(m)} members")

    def evaluate(label, mem):
        t = np.mean([m[0] for m in mem], axis=0)
        a = np.mean([m[1] for m in mem], axis=0)
        tm = metrics_from_probs(test_labels, t)
        am = metrics_from_probs(auto_labels, a)
        print(f"{label:34s} [{len(mem):2d}] | test acc={tm['accuracy']:.4f} f1={tm['macro_f1']:.4f} qwk={tm['qwk']:.4f}"
              f" | auto acc={am['accuracy']:.4f} f1={am['macro_f1']:.4f} qwk={am['qwk']:.4f}")
        log_result({"model": f"v31_{label}", "n_members": len(mem), "test_tta": tm, "auto_test_tta": am})
        return tm, am

    print("\n===== individual families (uniform average within family) =====")
    for f, m in fam_members.items():
        if m:
            evaluate(f, m)

    print("\n===== all pre-specified family combinations (uniform average) =====")
    names = [f for f in FAMILIES if fam_members[f]]
    for r in range(2, len(names) + 1):
        for combo in itertools.combinations(names, r):
            mem = [m for f in combo for m in fam_members[f]]
            evaluate("+".join(combo), mem)

    print("\n===== equal-weight-per-family (each family contributes one averaged vote) =====")
    for r in range(2, len(names) + 1):
        for combo in itertools.combinations(names, r):
            t = np.mean([np.mean([m[0] for m in fam_members[f]], axis=0) for f in combo], axis=0)
            a = np.mean([np.mean([m[1] for m in fam_members[f]], axis=0) for f in combo], axis=0)
            tm = metrics_from_probs(test_labels, t)
            am = metrics_from_probs(auto_labels, a)
            print(f"{'famavg:' + '+'.join(combo):34s} [{len(combo):2d}] | test acc={tm['accuracy']:.4f} "
                  f"f1={tm['macro_f1']:.4f} qwk={tm['qwk']:.4f} | auto acc={am['accuracy']:.4f} "
                  f"f1={am['macro_f1']:.4f} qwk={am['qwk']:.4f}")
            log_result({"model": f"v31_famavg_{'+'.join(combo)}", "n_families": len(combo),
                        "test_tta": tm, "auto_test_tta": am})

    print("\nreference: round 24 CV 0.7144/0.7136, round 25 bag 0.7180/0.7031, "
          "round 29 nocw bag 0.7198/0.7156, round 11 (selected on test) 0.7144/0.7123")


if __name__ == "__main__":
    main()
