# Knee Osteoarthritis KL Grading

Automatic Kellgren–Lawrence (KL) grading of knee radiographs, 0–4, on the
OAI-derived dataset of Chen et al., plus models and cross-cohort analysis for
two additional datasets.

**Best result: 73.3% accuracy, 0.741 macro F1, QWK 0.867** on the held-out test
split — against a published baseline of 69.7% on the same data (Chen et al.).

A full account of the work, including every negative result and two
methodological problems found in the evaluation setup, is in **[REPORT.md](REPORT.md)**.

---

## Results

### Main task (OAI, 1,656-image test split)

| model | test acc | test macro F1 | test QWK |
|---|---|---|---|
| published baseline (Chen et al.) | 0.697 | — | — |
| best single model (DenseNet201, 299px) | 0.699 | 0.704 | 0.844 |
| round-11 ensemble (5 models, selected on test) | 0.714 | 0.712 | 0.852 |
| **round-36 ensemble (7 families, no selection)** | **0.733** | **0.741** | **0.867** |

The headline model is an unweighted average of seven independently-trained
*families* of models. It is not tuned on the test set in any way — see
[REPORT.md § Methodological caveats](REPORT.md#methodological-caveats) for why
that distinction matters and why the round-11 number was inflated.

### Secondary task (`batch_2000` cohort, 393-knee test split)

| model | acc | macro F1 | QWK |
|---|---|---|---|
| our OAI ensemble, zero-shot | 0.511 | 0.487 | 0.743 |
| **dedicated model (round 40/41)** | **0.613** | **0.595** | **0.848** |

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install tensorflow[and-cuda] scikit-learn xgboost pillow numpy
```

Trained on a single NVIDIA H200; a full DenseNet201 run at 299px takes roughly
10 minutes.

### Data

Not included in this repository (19 GB). The main dataset is the
OAI-derived KL grading set of Chen et al.
([Mendeley 56rmx5bjcr](https://data.mendeley.com/datasets/56rmx5bjcr/1)),
expected at:

```
data/KneeXrayData/ClsKLData/kneeKL224/{train,val,test,auto_test}/{0,1,2,3,4}/
data/KneeXrayData/ClsKLData/kneeKL299/{train,val,test,auto_test}/{0,1,2,3,4}/
```

Splits: 5,778 train / 826 val / 1,656 test / 1,526 auto_test.

> **Note:** several popular "knee KL grading" datasets on Kaggle and Mendeley are
> re-hosts of exactly this data (the 9,786-image, 224px set *is* these four
> splits combined). Training on one of them and evaluating here silently
> contaminates the test set. See [REPORT.md § External datasets](REPORT.md#external-datasets).

## Usage

Predict with the `batch_2000` model on images or a directory:

```bash
python src/predict_userdata.py path/to/images/
```

Reproduce the headline OAI ensemble (checkpoints must exist):

```bash
python src/ensemble_v31.py       # cross-configuration ensemble
```

Train the main model families from scratch:

```bash
python src/train_v24_cv.py       # 5-fold cross-validation ensemble
python src/train_v25_trainval.py # train+val, fixed schedule
python src/train_v33_arch_diversity.py  # ConvNeXtTiny / EfficientNetB3 families
```

## Repository layout

```
src/
  data.py, models.py            core dataset + backbone definitions
  train.py … train_v44_*.py     one script per experiment round
  ensemble_v31.py               cross-configuration ensembling
  ablation_v11*.py              leave-one-out and subset ablations
  analysis_v21.py               error analysis, ordinal thresholds
  prior_correction_v22.py       per-class decision reweighting
  gornale_v28_crossdataset.py   cross-dataset probe
  predict_userdata.py           inference for the batch_2000 model
results/
  results_v*.jsonl              metrics for every run
  train_v*_log.txt              full training logs
```

Checkpoints (15 GB) and cached probabilities are gitignored; every script
regenerates what it needs.

## What actually worked

Across 44 rounds, one pattern held throughout: **ensemble members that differ
in their training *configuration* help; members that differ only by random seed
do not.** Adding EfficientNetB3 improved the ensemble despite scoring 7.5
points below every DenseNet family on its own, while five-seed bagging of the
best model contributed nothing. The corollary — a better standalone model is
not necessarily a better ensemble member — accounts for most of the negative
results in [REPORT.md](REPORT.md).
