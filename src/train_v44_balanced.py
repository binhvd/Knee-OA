"""Round 44: extended dataset, resolution preserved AND distribution capped.

Round 43 isolated why the extended data hurt. Restoring high resolution
recovered macro F1 (0.506 -> 0.580) and QWK (0.804 -> 0.826) but left accuracy
at 0.565, still far below round 40's 0.621, so resolution was only part of the
problem. The rest is distribution: the 2,780 new knees are 71% grade 0, which
pushes the training mix to 56% grade 0 against a test set that is 29%, and
round 43's confusion shows the resulting distortion -- grade-2 recall collapsed
to 0.369 while grade 1 was over-predicted at precision 0.403. Inverse-frequency
class weighting did not compensate.

So this caps grades 0 and 2 at 900 knees each while keeping every grade 1, 3
and 4 knee, giving [900, 450, 901, 239, 79] = 2,569 training knees: still 63%
more than round 40's 1,573, but with the skew removed. Capping is done by
patient, so both knees of a person are kept or dropped together.

Everything else is unchanged from rounds 40/43 -- OAI-pretrained init, 5-fold
patient-grouped CV, evaluation on batch_2000's original 393-knee high-res test
split whose patients are excluded from training. Beating 0.621 means the extra
knees carry signal once the distribution is fixed; landing near 0.565 again
means the problem was never the distribution.
"""


import json
import pathlib
import re
import time

import numpy as np
from tensorflow import keras
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, classification_report

from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v44"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v44.jsonl"
ROOT = pathlib.Path(__file__).resolve().parent.parent / "data" / "userdata_ext" / "prepped299_balanced"
OAI_CKPTS = [RESULTS_DIR / "checkpoints_v25" / f"densenet201_299px_trainval_seed{s}.keras" for s in range(3)]
N_FOLDS = 5


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def patient_id(path):
    return re.match(r"(\d+)K\d+", pathlib.Path(path).name).group(1)


def list_split(split):
    paths, labels = [], []
    for g in range(5):
        for p in sorted((ROOT / split / str(g)).glob("*.png")):
            paths.append(str(p))
            labels.append(g)
    return paths, labels


def load_ckpt(path):
    return keras.models.load_model(
        path, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": BACKBONES["densenet201"][1]},
    )


def train_fold(fold, tr_p, tr_l, va_p, va_l, epochs_head=10, epochs_ft=30):
    ckpt = CKPT_DIR / f"densenet201_299px_balfold{fold}.keras"
    if ckpt.exists():
        print(f"\n===== v44 fold {fold}: reusing checkpoint =====")
        return ckpt, 0.0
    keras.utils.set_random_seed(400 + fold)
    print(f"\n===== v44 fold {fold}: train={len(tr_p)} val={len(va_p)} =====")

    model, base = train_v9.build_model("densenet201")
    src = load_ckpt(OAI_CKPTS[fold % len(OAI_CKPTS)])
    base.set_weights(src.get_layer("densenet201").get_weights())
    del src

    train_ds = train_v9.make_dataset(tr_p, tr_l, augment=True, shuffle=True)
    val_ds = train_v9.make_dataset(va_p, va_l)
    cw = train_v9.class_weights(tr_l)
    loss = train_v9.ordinal_aware_loss(0.3)

    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
              verbose=2)

    unfreeze_for_finetune(base)
    steps = max(1, len(tr_p) // train_v9.BATCH_SIZE)
    sched = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=sched, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_ft, class_weight=cw,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
              verbose=2)
    t = time.time() - t0
    model.save(ckpt)
    return ckpt, t


def main():
    paths, labels = list_split("train")
    groups = [patient_id(p) for p in paths]
    paths, labels, groups = np.array(paths), np.array(labels), np.array(groups)
    te_p, te_l = list_split("test")
    te_l = np.array(te_l)
    print(f"trainable: {len(paths)} knees / {len(set(groups))} patients")
    print(f"holdout:   {len(te_p)} knees / {len(set(patient_id(p) for p in te_p))} patients")
    print(f"train dist {np.bincount(labels, minlength=5)}   holdout dist {np.bincount(te_l, minlength=5)}")

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_probs = []
    for fold, (tr, va) in enumerate(sgkf.split(paths, labels, groups=groups)):
        assert not (set(groups[tr]) & set(groups[va])), "patient leaked across folds"
        ckpt, t = train_fold(fold, paths[tr].tolist(), labels[tr].tolist(),
                             paths[va].tolist(), labels[va].tolist())
        keras.backend.clear_session()
        model = load_ckpt(ckpt)
        p = train_v9.predict_tta(model, te_p)
        m = metrics_from_probs(te_l, p)
        print(f"--- v44 fold {fold} holdout(TTA) --- {m}")
        log_result({"model": f"densenet201_v44_balfold{fold}", "train_time_sec": round(t, 1),
                    "holdout": m, "checkpoint": str(ckpt), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
        fold_probs.append(p)
        keras.backend.clear_session()

    ens = np.mean(fold_probs, axis=0)
    m = metrics_from_probs(te_l, ens)
    print(f"\n===== v44: 5-FOLD CV ENSEMBLE (extended data) on the 393-knee high-res test =====\n{m}")
    log_result({"model": "densenet201_v44_5fold_cv_extmodel", "holdout": m})
    np.savez(RESULTS_DIR / "v44_balanced_probs.npz", probs=ens, labels=te_l)

    pred = np.argmax(ens, axis=1)
    print("\nconfusion (rows=true, cols=pred):")
    print(confusion_matrix(te_l, pred, labels=[0, 1, 2, 3, 4]))
    print(classification_report(te_l, pred, digits=3))
    accs = [metrics_from_probs(te_l, p)["accuracy"] for p in fold_probs]
    print(f"per-fold acc: {[round(a,4) for a in accs]}  mean={np.mean(accs):.4f} std={np.std(accs):.4f}")

    # round-40 model (trained on batch_2000 only) on the SAME holdout, for a like-for-like comparison
    print("\n===== round-40 model (1,573 training knees) on the same holdout =====")
    v40 = [RESULTS_DIR / "checkpoints_v40" / f"densenet201_299px_userfold{f}.keras" for f in range(5)]
    v40 += [RESULTS_DIR / "checkpoints_v38" / f"densenet201_299px_oaipre_seed{s}.keras" for s in range(2)]
    old_probs = []
    for ck in v40:
        if not ck.exists():
            continue
        model = load_ckpt(ck)
        old_probs.append(train_v9.predict_tta(model, te_p))
        keras.backend.clear_session()
    if old_probs:
        om = metrics_from_probs(te_l, np.mean(old_probs, axis=0))
        print(f"round-40+38 7-member ensemble: {om}")
        log_result({"model": "v40_ensemble_on_v42_holdout", "holdout": om})
        np.savez(RESULTS_DIR / "v40_on_ext_holdout_probs.npz", probs=np.mean(old_probs, axis=0), labels=te_l)


if __name__ == "__main__":
    main()
