"""Round 38: train with the user-supplied batch_2000 dataset.

Round 37's probe: our OAI ensemble scores accuracy 0.511 / QWK 0.742 zero-shot
on this dataset's held-out test split, versus 0.318 / 0.592 on Gornale and
~0.72 / ~0.86 at home. QWK 0.742 means the severity ordering genuinely
transfers -- this is the same grading protocol, unlike Gornale -- with a
moderate calibration offset at the top end (we call 32 of their 61 grade-3
knees grade 2, and catch only 8 of 20 grade-4s). That partial compatibility
is why naive pooling is worth trying here when it failed for Gornale.

Three arms, all evaluated on OUR OAI test/auto_test so they are comparable to
every previous round:

  pooled       -- OAI train+val + their train split, one head. Straightforward
                  extra supervision; viable only because the protocols match.
  seqtransfer  -- pretrain on their data, re-initialise the head, fine-tune on
                  OAI. Round 35 showed this is how an external cohort contributes
                  even under calibration mismatch: the head is discarded so no
                  foreign calibration survives, and the differently-initialised
                  backbone yields a decorrelated ensemble member.
  oaipre       -- the reverse: start from OAI-trained weights and fine-tune on
                  their data, then evaluate back on OAI. Included because it
                  tests whether their data adds anything once OAI features
                  already exist.

Their train split is used with the '_aug_' copies included, since those are how
the authors balanced grades 3 and 4 (79 grade-4 originals padded to 457), and
grade 4 is our scarcest class (200 in OAI train+val). Their test split is never
trained on and is reported separately.
"""
import json
import os
import pathlib
import time

import numpy as np
from tensorflow import keras

from models import BACKBONES, unfreeze_for_finetune
from train_v2 import metrics_from_probs
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v38"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "results_v38.jsonl"
USER_ROOT = pathlib.Path(__file__).resolve().parent.parent / "data" / "userdata" / "prepped299"

SEEDS = [0, 1]
ARMS = os.environ.get("V38_ARMS", "pooled,seqtransfer,oaipre").split(",")


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def list_user(split):
    paths, labels = [], []
    for g in range(5):
        for p in sorted((USER_ROOT / split / str(g)).glob("*.png")):
            paths.append(str(p))
            labels.append(g)
    return paths, labels


def load_ckpt(path):
    return keras.models.load_model(
        path, compile=False, safe_mode=False,
        custom_objects={"preprocess_input": BACKBONES["densenet201"][1]},
    )


def run_stage(model, base, paths, labels, epochs_head, epochs_ft, lambda_reg=0.3, fresh_head_only=False):
    ds = train_v9.make_dataset(paths, labels, augment=True, shuffle=True)
    cw = train_v9.class_weights(labels)
    loss = train_v9.ordinal_aware_loss(lambda_reg)
    if epochs_head:
        model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, nesterov=True),
                      loss=loss, metrics=["accuracy"])
        model.fit(ds, epochs=epochs_head, class_weight=cw, verbose=2)
    unfreeze_for_finetune(base)
    steps = max(1, len(paths) // train_v9.BATCH_SIZE)
    sched = keras.optimizers.schedules.CosineDecay(1e-4, epochs_ft * steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=sched, momentum=0.9, nesterov=True),
                  loss=loss, metrics=["accuracy"])
    t0 = time.time()
    model.fit(ds, epochs=epochs_ft, class_weight=cw, verbose=2)
    return time.time() - t0


def build_from(backbone_source=None):
    model, base = train_v9.build_model("densenet201")
    if backbone_source is not None:
        src = load_ckpt(backbone_source)
        base.set_weights(src.get_layer("densenet201").get_weights())
        del src
    return model, base


def train_arm(arm, seed, oai_paths, oai_labels, user_paths, user_labels):
    ckpt = CKPT_DIR / f"densenet201_299px_{arm}_seed{seed}.keras"
    if ckpt.exists():
        print(f"\n===== v38 [{arm}] seed={seed}: reusing checkpoint =====")
        return ckpt, 0.0
    keras.utils.set_random_seed(seed)
    print(f"\n===== v38 [{arm}] seed={seed} =====")

    if arm == "pooled":
        model, base = build_from()
        t = run_stage(model, base, oai_paths + user_paths, oai_labels + user_labels, 15, 45)
    elif arm == "seqtransfer":
        pre = CKPT_DIR / f"userpretrained_seed{seed}.keras"
        if not pre.exists():
            m, b = build_from()
            run_stage(m, b, user_paths, user_labels, 10, 25)
            m.save(pre)
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
        model, base = build_from(pre)
        t = run_stage(model, base, oai_paths, oai_labels, 15, 45)
    elif arm == "oaipre":
        oai_ckpt = RESULTS_DIR / "checkpoints_v25" / f"densenet201_299px_trainval_seed{seed}.keras"
        model, base = build_from(oai_ckpt)
        t = run_stage(model, base, user_paths, user_labels, 5, 20)
    else:
        raise ValueError(arm)

    model.save(ckpt)
    return ckpt, t


def main():
    tr_p, tr_l = train_v9.list_split("train")
    va_p, va_l = train_v9.list_split("val")
    oai_paths, oai_labels = tr_p + va_p, tr_l + va_l
    user_paths, user_labels = list_user("train")
    ut_paths, ut_labels = list_user("test")
    print(f"OAI train+val: {len(oai_paths)}   user train: {len(user_paths)}   user test: {len(ut_paths)}")

    test_paths, test_labels = train_v9.list_split("test")
    auto_paths, auto_labels = train_v9.list_split("auto_test")

    for arm in ARMS:
        tps, aps = [], []
        for seed in SEEDS:
            ckpt, t = train_arm(arm, seed, oai_paths, oai_labels, user_paths, user_labels)
            keras.backend.clear_session()
            model = load_ckpt(ckpt)
            tp = train_v9.predict_tta(model, test_paths)
            ap = train_v9.predict_tta(model, auto_paths)
            up = train_v9.predict_tta(model, ut_paths)
            tm, am = metrics_from_probs(test_labels, tp), metrics_from_probs(auto_labels, ap)
            um = metrics_from_probs(ut_labels, up)
            print(f"--- v38 [{arm}] seed={seed} OAI test  --- {tm}")
            print(f"--- v38 [{arm}] seed={seed} OAI auto  --- {am}")
            print(f"--- v38 [{arm}] seed={seed} USER test --- {um}")
            log_result({"model": f"densenet201_v38_{arm}_seed{seed}", "train_time_sec": round(t, 1),
                        "test_tta": tm, "auto_test_tta": am, "user_test": um,
                        "checkpoint": str(ckpt), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            tps.append(tp); aps.append(ap)
            keras.backend.clear_session()

        bt, ba = np.mean(tps, axis=0), np.mean(aps, axis=0)
        tm, am = metrics_from_probs(test_labels, bt), metrics_from_probs(auto_labels, ba)
        print(f"\n===== v38 [{arm}] {len(SEEDS)}-seed family =====\nOAI test: {tm}\nOAI auto: {am}")
        log_result({"model": f"densenet201_v38_{arm}_family", "test_tta": tm, "auto_test_tta": am})
        np.savez(RESULTS_DIR / f"v38_{arm}_probs.npz", test=bt, auto=ba)

    print("\nreference: v25 (OAI only, same recipe) test 0.7216 | 7-family ensemble test 0.7331 auto 0.7143")


if __name__ == "__main__":
    main()
