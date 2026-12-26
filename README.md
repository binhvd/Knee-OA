# Knee Osteoarthritis Severity Grading

Code for the paper "Training Procedure, Backbone Choice and Ensemble Diversity in
Knee Osteoarthritis Severity Grading". The networks assign Kellgren-Lawrence (KL)
grades 0-4 to knee radiographs from the OAI-derived dataset of Chen et al.

## Results on the original test split (1,656 images)

| Model | Accuracy | Macro F1 | QWK |
|---|---|---|---|
| Seven-family ensemble, 20 networks (first stage) | 0.726 | 0.729 | 0.866 |
| ConvNeXt-Large, mean of five single networks | 0.751 | 0.749 | 0.883 |
| **Final model, ConvNeXt-Large and EfficientNetV2-L, 10 networks** | **0.755** | **0.754** | **0.881** |

The final model was chosen by patient-grouped five-fold cross-validation
(`second_stage/PLAN.md`) and then applied to the test split once. The test split was
used repeatedly during the first stage. Without adaptation, the final model reaches an
accuracy of only 0.397 on the Gornale dataset. The code is for research, not for clinical use.

## Contents

- `first_stage/`: the seven-family ensemble and the experiments that preceded it (TensorFlow).
  `src/` holds one script per experiment, `run_member.py` trains one network of the
  ensemble, `probs/` holds its predictions and `results/` the original result files.
- `second_stage/`: the final model and the control experiments (PyTorch, timm), with all
  cross-validated and test predictions.
- `figures/`: script and data for the figures of the paper.

Images and trained weights are not included.

## Data

Download the [OAI-derived dataset](https://data.mendeley.com/datasets/56rmx5bjcr/1) and,
for the external evaluation and families F4 and F7, the
[Gornale dataset](https://doi.org/10.17632/t9ndx37v5h.1):

```
data/KneeXrayData/ClsKLData/kneeKL299/{train,val,test,auto_test}/{0,1,2,3,4}/
data/gornale/MedicalExpert-I/
```

`first_stage/run_member.py` and all scripts in `second_stage/` expect the images of `val`
to be moved into `train`, which gives 6,604 images. The folders of `val` must remain, empty.

## Usage

The two stages need separate environments.

```bash
# First stage: families F1 (5 networks), F2-F4 (3 each), F5-F7 (2 each)
pip install -r first_stage/requirements.txt
python first_stage/run_member.py F2 0            # family, index

# Second stage: number of parallel runs, then a list of jobs
pip install -r second_stage/requirements.txt
cd second_stage
./queue.sh 2 < jobs_screen.txt                   # candidate backbones, first fold
./queue.sh 2 < jobs_full.txt                     # remaining folds of the final model
./queue.sh 2 < jobs_controls.txt                 # control experiments
python cvstats.py                                # cross-validated comparison
python predict_test.py cnl_ord && python predict_test.py eff_ord
python test_stats.py                             # comparison on the test split

# Figures
python figures/make_figures.py
```

`cvstats.py` and `test_stats.py` reproduce the reported values from the stored predictions,
without images or a GPU. Finished folds are skipped by `train.py`, and `predict_test.py`
stops if its output exists; remove the files in `oof/` or `test_*.npz` to repeat a run.

Keep the pinned Keras version of the first stage. With Keras 3.16.0, dropout was inactive in
these networks, and `run_member.py` stops if it detects this. Families F3 and F4 were trained
with an unintentionally shortened schedule; `F3fix` and `F4fix` train them with complete epochs.

## Licence

The code is released under the MIT License (see `LICENSE`). The datasets are not part of this
repository and are subject to the terms of their providers.
