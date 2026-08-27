"""Evaluate the already-trained convnextsmall_ordinal checkpoint (round 17
training succeeded; only the reload-for-eval step in train_v17.py failed on
ConvNeXt's anonymous-lambda preprocessing)."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tensorflow import keras
from data import list_split
from train_v2 import predict_tta, metrics_from_probs
from train_v5 import log_result, ordinal_aware_loss

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
ckpt_path = RESULTS_DIR / "checkpoints_v5" / "convnextsmall_ordinal.keras"

test_paths, test_labels = list_split("test")
auto_paths, auto_labels = list_split("auto_test")

model = keras.models.load_model(
    ckpt_path, safe_mode=False,
    custom_objects={"loss_fn": ordinal_aware_loss(0.3)},
)
test_probs = predict_tta(model, test_paths)
auto_probs = predict_tta(model, auto_paths)
test_m = metrics_from_probs(test_labels, test_probs)
auto_m = metrics_from_probs(auto_labels, auto_probs)
print(f"--- convnextsmall_v17_ordinal test(TTA) --- {test_m}")
print(f"--- convnextsmall_v17_ordinal auto_test(TTA) --- {auto_m}")
log_result({"model": "convnextsmall_v17_ordinal", "test_tta": test_m, "auto_test_tta": auto_m,
            "checkpoint": str(ckpt_path)})
