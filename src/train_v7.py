"""Round 7: replace the softmax head with a traditional ML classifier.
Use fine-tuned CNN backbones purely as feature extractors (frozen, no
further training), extract embeddings for every split, and fit XGBoost /
SVM / Random Forest / Logistic Regression on top. Classical classifiers can
sometimes carve better decision boundaries than a single linear softmax
layer on a small, imbalanced feature set, and they're nearly free to try
once the embeddings exist.
"""
import json
import sys
import pathlib

import numpy as np
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from tensorflow.keras import layers

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split, make_dataset_from_paths, class_weights, IMG_SIZE
from models import BACKBONES
from train_v2 import metrics_from_probs, BATCH_SIZE

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS_PATH = RESULTS_DIR / "results_v7.jsonl"

DENSENET_CKPT = RESULTS_DIR / "checkpoints_v4" / "densenet201_sgd.keras"
HYBRID_CKPT = RESULTS_DIR / "checkpoints_v6" / "hybrid_densenet201+convnexttiny.keras"


def log_result(record):
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def _fresh_backbone(name, loaded_submodel):
    """Build a standalone (name -> pooled-feature) model from a fresh Input
    and copy the trained sub-model's weights in. Keras Model objects keep
    their OWN construction-time `.input`/`.output` even when nested inside
    another model, so slicing a bigger loaded model via `.output` silently
    grabs the wrong (disconnected) tensor. get_weights()/set_weights() don't
    have that problem -- they just move parameter arrays."""
    ctor, preprocess = BACKBONES[name]
    inp = keras.Input(shape=(*IMG_SIZE, 3))
    x = layers.Lambda(preprocess)(inp)
    base = ctor(include_top=False, weights=None, input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.set_weights(loaded_submodel.get_weights())
    feat = base(x, training=False)
    return inp, feat


def build_densenet_extractor():
    loaded = keras.models.load_model(DENSENET_CKPT, compile=False)
    loaded_base = loaded.get_layer("densenet201")
    inp, feat = _fresh_backbone("densenet201", loaded_base)
    return keras.Model(inp, feat)


def build_hybrid_extractor():
    loaded = keras.models.load_model(HYBRID_CKPT, compile=False)
    loaded_densenet = loaded.get_layer("densenet201")
    loaded_convnext = loaded.get_layer("convnext_tiny")
    loaded_fusion_dense = [l for l in loaded.layers if isinstance(l, keras.layers.Dense)][-2]

    inp, feat_a = _fresh_backbone("densenet201", loaded_densenet)
    x_b = layers.Lambda(BACKBONES["convnexttiny"][1])(inp)
    base_b = keras.applications.ConvNeXtTiny(include_top=False, weights=None, input_shape=(*IMG_SIZE, 3), pooling="avg")
    base_b.set_weights(loaded_convnext.get_weights())
    feat_b = base_b(x_b, training=False)

    fused_in = layers.Concatenate()([feat_a, feat_b])
    fusion_dense = layers.Dense(256, activation="relu")
    fused = fusion_dense(fused_in)
    fusion_dense.set_weights(loaded_fusion_dense.get_weights())
    return keras.Model(inp, fused)


FEATURE_SOURCES = {
    "densenet201_v4": (DENSENET_CKPT, build_densenet_extractor),
    "hybrid_v6": (HYBRID_CKPT, build_hybrid_extractor),
}


def extract_features(extractor, paths):
    ds = make_dataset_from_paths(paths, [0] * len(paths), batch_size=BATCH_SIZE)
    return extractor.predict(ds, verbose=0)


def run_classifiers(name, X_train, y_train, X_val, y_val, X_test, y_test, X_auto, y_auto):
    scaler = StandardScaler().fit(X_train)
    Xs_train, Xs_val, Xs_test, Xs_auto = (scaler.transform(x) for x in (X_train, X_val, X_test, X_auto))
    cw = class_weights(list(y_train))
    sample_weight = np.array([cw[int(y)] for y in y_train])

    classifiers = {
        "xgboost": xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
            num_class=5, eval_metric="mlogloss", tree_method="hist", device="cuda",
        ),
        "svm_rbf": SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    }

    for clf_name, clf in classifiers.items():
        if clf_name == "xgboost":
            clf.fit(X_train, y_train, sample_weight=sample_weight)
            test_probs = clf.predict_proba(X_test)
            auto_probs = clf.predict_proba(X_auto)
        else:
            clf.fit(Xs_train, y_train, sample_weight=sample_weight) if clf_name != "random_forest" else clf.fit(Xs_train, y_train)
            test_probs = clf.predict_proba(Xs_test)
            auto_probs = clf.predict_proba(Xs_auto)

        test_m = metrics_from_probs(y_test, test_probs)
        auto_m = metrics_from_probs(y_auto, auto_probs)
        key = f"{name}_{clf_name}"
        print(f"--- {key} test --- {test_m}")
        print(f"--- {key} auto_test --- {auto_m}")
        log_result({"model": key, "test_tta": test_m, "auto_test_tta": auto_m})


def main():
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    for name, (ckpt_path, build_extractor) in FEATURE_SOURCES.items():
        if not ckpt_path.exists():
            print(f"skip {name}: checkpoint not found at {ckpt_path}")
            continue
        print(f"\n===== v7: feature source {name} =====")
        extractor = build_extractor()
        X_train = extract_features(extractor, train_paths)
        X_val = extract_features(extractor, val_paths)
        X_test = extract_features(extractor, test_paths)
        X_auto = extract_features(extractor, auto_paths)
        print(f"feature dim: {X_train.shape[1]}")

        run_classifiers(name, X_train, np.array(train_labels), X_val, np.array(val_labels),
                         X_test, np.array(test_labels), X_auto, np.array(auto_labels))
        keras.backend.clear_session()

    print("\n\n===== SUMMARY v7 =====")
    records = [json.loads(l) for l in open(RESULTS_PATH) if json.loads(l).get("test_tta")]
    records.sort(key=lambda r: r["test_tta"]["accuracy"], reverse=True)
    for r in records:
        t = r["test_tta"]
        print(f"{r['model']:35s} acc={t['accuracy']:.4f} f1={t['macro_f1']:.4f} qwk={t['qwk']:.4f}")


if __name__ == "__main__":
    main()
