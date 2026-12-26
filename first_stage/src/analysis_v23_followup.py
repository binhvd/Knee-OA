"""Follow-up to round 23: the 0-vs-1 specialist lost to the 5-model ensemble
on 0-vs-1 AUC (0.719 vs 0.800). But that compares 1 model against 5, so it
conflates two different explanations:

  (a) specialization genuinely hurts -- training on only grades 0/1 removes
      the context of what grades 2-4 look like, which apparently helps
      calibrate where "doubtful" ends and "definite" begins; or
  (b) the specialist is simply out-gunned 1-vs-5, and a specialist
      *ensemble* would close the gap.

The discriminating check: compare the specialist against a SINGLE 5-class
model (densenet201_v9_299px -- same backbone, same resolution, same recipe,
same TTA, differing only in whether it was trained on 2 classes or 5). If
the single 5-class model also beats the specialist, explanation (a) holds
and the idea is dead. If the specialist wins that matchup, (b) holds and a
specialist ensemble is worth training.
"""
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.metrics import roc_auc_score, accuracy_score

import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
CACHE_PATH = RESULTS_DIR / "ensemble_probs.npz"
SPECIALIST_CKPT = RESULTS_DIR / "checkpoints_v23" / "densenet201_299px_grade01_specialist.keras"
DENSENET_299_CKPT = RESULTS_DIR / "checkpoints_v9" / "densenet201_299px.keras"


def main():
    cache = np.load(CACHE_PATH)
    ens = {s: cache[s] for s in ("test", "auto")}
    labels = {s: cache[f"{s}_labels"] for s in ("test", "auto")}

    paths = {"test": train_v9.list_split("test")[0], "auto": train_v9.list_split("auto_test")[0]}

    def probs_for(ckpt):
        model = keras.models.load_model(
            ckpt, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": keras.applications.densenet.preprocess_input},
        )
        out = {s: train_v9.predict_tta(model, paths[s]) for s in ("test", "auto")}
        keras.backend.clear_session()
        return out

    spec = probs_for(SPECIALIST_CKPT)
    single = probs_for(DENSENET_299_CKPT)

    print("\n===== 0-vs-1 discrimination (true-0/1 images only) =====")
    print(f"{'split':6s} {'specialist':>12s} {'single 5-class':>16s} {'5-model ens':>13s}")
    for s in ("test", "auto"):
        y = labels[s]
        mask = y <= 1
        y01 = y[mask]

        spec_score = spec[s][mask][:, 1]

        sg = single[s][mask]
        single_score = sg[:, 1] / np.maximum(sg[:, 0] + sg[:, 1], 1e-12)

        e = ens[s][mask]
        ens_score = e[:, 1] / np.maximum(e[:, 0] + e[:, 1], 1e-12)

        print(f"{s:6s} {roc_auc_score(y01, spec_score):12.4f} {roc_auc_score(y01, single_score):16.4f} "
              f"{roc_auc_score(y01, ens_score):13.4f}")

    print("\n===== does the specialist add anything to the ensemble's 0/1 score? =====")
    print("(average the specialist's 0/1 score with the ensemble's, then re-measure AUC)")
    for s in ("test", "auto"):
        y = labels[s]
        mask = y <= 1
        y01 = y[mask]
        e = ens[s][mask]
        ens_score = e[:, 1] / np.maximum(e[:, 0] + e[:, 1], 1e-12)
        spec_score = spec[s][mask][:, 1]
        for w in (0.0, 0.25, 0.5):
            blended = (1 - w) * ens_score + w * spec_score
            print(f"{s:6s} w_specialist={w:.2f}  AUC={roc_auc_score(y01, blended):.4f}")


if __name__ == "__main__":
    main()
