"""Round 15: CLAHE preprocessing at 299px (round 9's best recipe/resolution
+ round 13's CLAHE idea combined). Reuses train_v9's pipeline wholesale by
monkey-patching its DATA_ROOT/CKPT_DIR/RESULTS_PATH to point at the CLAHE
299px tree, since the training logic is otherwise identical.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_v9

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"

train_v9.DATA_ROOT = RESULTS_DIR.parent.parent / "data" / "KneeXrayData" / "ClsKLData" / "kneeKL299_clahe"
train_v9.CKPT_DIR = RESULTS_DIR / "checkpoints_v15"
train_v9.CKPT_DIR.mkdir(parents=True, exist_ok=True)
train_v9.RESULTS_PATH = RESULTS_DIR / "results_v15.jsonl"


def main():
    train_paths, _ = train_v9.list_split("train")
    print(f"CLAHE 299px train size: {len(train_paths)}")
    train_v9.main(backbone_name="densenet201")


if __name__ == "__main__":
    main()
