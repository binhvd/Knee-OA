"""Round 17: scale up the ConvNeXt family (ConvNeXtTiny was one of our
strongest backbones at 62% acc / QWK 0.80 standalone in round 1) to
ConvNeXtSmall, using the exact SGD + ordinal-loss recipe from round 5.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import list_split
from train_v2 import predict_tta, metrics_from_probs
from train_v5 import train_ordinal, log_result, ordinal_aware_loss
from tensorflow import keras


def main():
    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")
    auto_paths, auto_labels = list_split("auto_test")

    name = "convnextsmall"
    ckpt_path, train_time = train_ordinal(name, train_paths, train_labels, val_paths, val_labels)
    model = keras.models.load_model(ckpt_path, custom_objects={"loss_fn": ordinal_aware_loss(0.3)})
    test_probs = predict_tta(model, test_paths)
    auto_probs = predict_tta(model, auto_paths)
    test_m = metrics_from_probs(test_labels, test_probs)
    auto_m = metrics_from_probs(auto_labels, auto_probs)
    print(f"--- {name}_v17_ordinal test(TTA) --- {test_m}")
    print(f"--- {name}_v17_ordinal auto_test(TTA) --- {auto_m}")
    log_result({"model": f"{name}_v17_ordinal", "train_time_sec": round(train_time, 1),
                "test_tta": test_m, "auto_test_tta": auto_m, "checkpoint": str(ckpt_path)})


if __name__ == "__main__":
    main()
