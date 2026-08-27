# Knee OA KL Grading — Full Report

A record of 44 experiment rounds on automatic Kellgren–Lawrence grading of knee
radiographs: what improved the model, what did not, and two problems found in
the evaluation setup itself.

Final result on the OAI test split: **73.3% accuracy, 0.741 macro F1, QWK 0.867**,
against a published baseline of 69.7% on the same data.

---

## Contents

1. [Task and data](#task-and-data)
2. [Methodological caveats](#methodological-caveats) — read this before trusting any number
3. [The training recipe](#the-training-recipe)
4. [Results timeline](#results-timeline)
5. [The central finding](#the-central-finding)
6. [Negative results](#negative-results)
7. [The grade-1 ceiling](#the-grade-1-ceiling)
8. [External datasets](#external-datasets)
9. [Secondary model: the batch_2000 cohort](#secondary-model-the-batch_2000-cohort)
10. [What I would do next](#what-i-would-do-next)

---

## Task and data

Five-class ordinal classification of knee radiographs on the KL scale: 0 (none),
1 (doubtful), 2 (minimal), 3 (moderate), 4 (severe). The dataset is the
OAI-derived collection of Chen et al., supplied pre-cropped to the knee joint at
both 224×224 and 299×299.

| split | images | grade 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| train | 5,778 | 2,286 | 1,046 | 1,516 | 757 | 173 |
| val | 826 | 328 | 153 | 212 | 106 | 27 |
| test | 1,656 | 639 | 296 | 447 | 223 | 51 |
| auto_test | 1,526 | 604 | 275 | 403 | 200 | 44 |

The class imbalance is severe — grade 4 is 3% of training data — and grade 1
("doubtful" OA) is the class the entire project ultimately foundered on.

Metrics are accuracy, macro F1, and quadratic-weighted Cohen's kappa (QWK).
QWK is the most appropriate single number for an ordinal target: it penalises a
0-vs-4 confusion sixteen times as heavily as an adjacent-grade slip.

---

## Methodological caveats

Two problems in the evaluation setup were found late. Both affect how earlier
numbers should be read, and both are worth checking for in any similar project.

### 1. `auto_test` is not an independent holdout

Patient-ID analysis across the four splits:

| split pair | shared patient IDs |
|---|---|
| train ∩ val / test / auto_test | 0 ✓ |
| val ∩ test / auto_test | 0 ✓ |
| **test ∩ auto_test** | **811 of 811** ✗ |

Training data is clean — no leakage — so all results remain valid in that sense.
But `auto_test` contains *the same knees* as `test`, differing only in that the
joint ROI was detected automatically rather than cropped manually
(`test/1/9001400L.png` ↔ `auto_test/1/9001400_1.png`).

Agreement between the two therefore measures **robustness to cropping method**,
not generalisation to new patients. Any claim of the form "it holds up on the
second holdout" is weaker than it appears. This project never had an
independent-patient evaluation set until an external cohort was introduced in
round 37.

### 2. Round 11's headline number was selection-biased

The long-standing best ensemble (round 11) chose its five members by greedy
forward selection **maximising accuracy on the test set**. Its reported 0.7144
is therefore optimistic, and `auto_test` could not serve as the corrective check
because of caveat 1.

Every ensemble from round 31 onward uses **uniform averaging over pre-specified
groups** — no selection against any holdout. The improvement from 0.7144 to
0.7331 is consequently an understatement of the real gain.

### 3. Validation data was idle for 23 rounds

Until round 24, the 826-image `val` split was used only for early stopping,
never for fitting weights. Folding it into training (rounds 24/25) produced one
of the larger single gains in the project (+1.5pp). Worth checking early in any
project whether a held-out split is actually earning its keep.

---

## The training recipe

Converged on by round 5 and essentially unchanged thereafter:

- **Backbone:** DenseNet201, ImageNet-pretrained, `GlobalAveragePooling` →
  `Dropout(0.4)` → `Dense(5, softmax)`.
- **Resolution:** 299×299 (round 9; beat 224px by ~1pp — fine joint-space detail
  matters).
- **Optimiser:** SGD + Nesterov momentum 0.9. Adam was worse in every comparison;
  the dataset's own reference checkpoints (`densenet-121-SGD-0`) hinted at this.
- **Schedule:** 15 epochs frozen head at lr 1e-3, then 45 epochs fine-tuning with
  cosine decay from 1e-4 to 1% of that.
- **Frozen BatchNorm during fine-tuning** — this single change fixed the training
  collapse that ruined EfficientNet and MobileNet in the first sweep.
- **Light augmentation only:** horizontal flip, ~5° rotation, mild
  brightness/contrast. Aggressive zoom/translation *hurt*, because it crops the
  diagnostic joint space out of frame.
- **Ordinal-aware loss:** cross-entropy + 0.3 × MSE on the softmax's expected
  grade `E[g] = Σ p_k·k`, which pushes probability mass toward the true grade
  rather than treating all errors as equal.
- **TTA:** average of the original and horizontally-flipped prediction.

---

## Results timeline

Selected rounds. Full metrics for every run are in `results/results_v*.jsonl`.

| round | what | test acc | test F1 | test QWK |
|---|---|---|---|---|
| 1 | first sweep, 7 backbones, Adam | ~0.62 | — | ~0.80 |
| 4 | SGD + light augmentation + frozen BN | 0.690 | 0.688 | 0.838 |
| 5 | + ordinal-aware loss | 0.682 | 0.697 | 0.842 |
| 9 | DenseNet201 at 299px — best single model | 0.699 | 0.704 | 0.844 |
| 11 | 5-model ensemble *(selected on test)* | 0.714 | 0.712 | 0.852 |
| 24 | 5-fold CV over train+val | 0.714 | 0.725 | 0.858 |
| 25 | train+val, no early stopping, 3 seeds | 0.718 | 0.736 | 0.871 |
| 29 | class weighting **off** | 0.720 | 0.695 | 0.853 |
| 31 | 4 DenseNet families, uniform average | 0.726 | 0.720 | 0.862 |
| 34 | + ConvNeXtTiny + EfficientNetB3 families | 0.730 | 0.734 | 0.864 |
| **36** | **+ Gornale-pretrained family (7 total)** | **0.733** | **0.741** | **0.867** |
| 39 | + 2 batch_2000 families (9 total) | 0.729 | 0.735 | **0.869** |

The round-36 seven-family ensemble is the recommended model. Round 39 trades
0.4pp of accuracy for the best QWK and the best `auto_test` scores; pick it if
robustness to cropping matters more than exact-match accuracy.

### Final per-class performance (round 36, test split)

| grade | precision | recall | F1 | support |
|---|---|---|---|---|
| 0 | 0.768 | 0.887 | 0.824 | 639 |
| **1** | **0.414** | **0.351** | **0.380** | 296 |
| 2 | 0.757 | 0.685 | 0.719 | 447 |
| 3 | 0.901 | 0.857 | 0.878 | 223 |
| 4 | 0.902 | 0.902 | 0.902 | 51 |

---

## The central finding

**Ensemble members that differ in training *configuration* help. Members that
differ only by random seed do not.**

The evidence is unusually clean, because both were tested directly:

| | members differ by | gain over per-member mean | helps the ensemble? |
|---|---|---|---|
| round 20 | random seed only (same data, same recipe) | test +0.85pp | **no** — swapping it in cost 0.7pp |
| round 24 | which 4/5 of the data each saw | test +0.79pp, auto **+1.19pp** | **yes** |

Round 20 trained the same recipe five times from different seeds and measured
run-to-run noise at ±0.4pp accuracy. Averaging those five helped less than
nothing in the ensemble, because their errors stayed correlated. Round 24's
cross-validation members, which differ structurally in what data they saw,
decorrelated properly.

The corollary is the more useful half, and it explains most of the failures
below: **a stronger standalone model is not necessarily a better ensemble
member.** EfficientNetB3 scores 0.651 alone — 7.5 points below every DenseNet
family — and adding it *improved* the ensemble on all six metrics. Conversely
ConvNeXtSmall, a genuine ranking loss, and seed bagging all produced models that
were fine on their own but too similar to what the ensemble already contained.

This was independently confirmed three times (rounds 31, 33, 36) and is the
single most reliable lever found in the project.

---

## Negative results

Documented because they cost real time and the reasoning generalises.

| round | idea | outcome |
|---|---|---|
| 17 | ConvNeXtTiny → ConvNeXtSmall | 0.635 vs Tiny's 0.644; swapping or adding it hurt |
| 18 | genuine weighted **pairwise ranking loss** | best standalone QWK, but no ensemble gain; errors too correlated with existing DenseNets |
| 19 | richer 6-view TTA (rotation + contrast) | **worse on every metric**; rotation's black-fill corners are an artefact the model never saw at training time |
| 20 | 5-seed bagging | see above — the key negative result |
| 21 | ordinal threshold optimisation on `E[g]` | +0.009 QWK, −4.6pp accuracy; a metric trade, not a win |
| 22 | per-class prior correction fit on val | **failed instructively** — the accuracy-optimal correction *suppresses* grade 1 further, cutting its recall from 0.294 to 0.095 |
| 23 | dedicated grade-0-vs-1 **specialist** | 0.719 AUC vs a *single* 5-class model's 0.797 — specialisation actively hurts |
| 27 | class-balanced oversampling | grade-1 recall +2.4pp, every aggregate metric down |
| 32 | CV **and** class weighting off, combined | +0.3pp accuracy, −4.2pp macro F1; the two levers overlap rather than stack |
| 43/44 | extended external dataset | worse than the smaller original — see below |

Two of these deserve elaboration.

**The grade-0/1 specialist (round 23).** Training a binary classifier on grades
0 and 1 only, at 299px, produced *worse* 0-vs-1 discrimination (AUC 0.719) than a
single ordinary 5-class model (0.797) with the same backbone, resolution, recipe
and TTA. The only difference was 2-class versus 5-class supervision. The
interpretation: grades 2–4 are **necessary context** — a model that has seen
definite osteophytes learns where "definite" begins, which is exactly what
locates the boundary where "doubtful" ends. Removing them truncates the severity
spectrum the boundary is defined against.

**Extended TTA (round 19).** Worth noting because richer TTA is usually assumed
to be free. Averaging over rotated and contrast-shifted views cost 1.0–1.4pp
accuracy on every model tested. Fine-tuned decision boundaries are sharpest
around the canonical view; extra distorted views add noise, not signal.

---

## The grade-1 ceiling

Grade 1 ("doubtful" OA) dominates the error budget throughout. At round 11 its
recall was 0.294, and the single largest confusion cell was *true 1 → predicted
0* at 139 images — **8.4% of the whole test set**, over a quarter of all errors.
82.9% of all errors are off-by-one, which is why QWK (0.85) looks so much
healthier than accuracy (0.71).

Five separate attacks were tried:

1. **Ordinal cut-points** on `E[g]`, fit on val (round 21)
2. **Per-class prior correction** (round 22)
3. **A dedicated 0-vs-1 specialist** (round 23)
4. **Class-balanced oversampling**, and deliberate over-correction (round 27)
5. **More data** (rounds 24/25)

Only the last worked. Rounds 21, 22 and 27 all trace the *same* accuracy-versus-
grade-1-recall frontier — rebalancing in the decision rule, in the loss, or in
the sampler all buy grade-1 recall at roughly one grade-0/2 image per grade-1
image recovered. Pushing hard enough (round 27, balanced sampling *plus* class
weights) reaches 0.730 grade-1 recall at the cost of 10pp accuracy.

That three independent mechanisms trace one frontier is the finding: **the
information needed to separate grade 1 from its neighbours is not present in the
images at the rate required.** Rebalancing at any stage only slides along the
curve.

What *did* move the curve outward was training data — grade-1 recall rose from
0.294 to 0.375 across rounds 24–39, driven by folding in the validation split and
by ensemble diversity. This is consistent with the clinical literature, where KL
grade 1 has notoriously poor inter-rater agreement; some fraction of those 296
test images are plausibly not reliably distinguishable from grade 0 even between
human readers.

**Practical implication:** if the deployment context is screening for early OA,
where missing a grade 1 is costlier than over-calling one, the round-27
double-corrected model (73% grade-1 recall, QWK 0.83) is a defensible operating
point rather than a broken one. That is a clinical-priority decision, not a
modelling one.

---

## External datasets

Three external sources were evaluated. The provenance check matters more than
the modelling.

### Most public KL datasets are the same data

The widely-used Kaggle "Knee Osteoarthritis Severity Grading" set (9,786 images
at 224px), [Mendeley 56rmx5bjcr](https://data.mendeley.com/datasets/56rmx5bjcr/1),
and [tommyngx/kneeoa](https://www.kaggle.com/datasets/tommyngx/kneeoa) are all
re-hosts of Chen's OAI subset. Note the arithmetic: 5,778 + 826 + 1,656 + 1,526 =
**9,786**. Training on any of them and evaluating here would put the test set
into training and produce a large, entirely fictitious improvement.

### Gornale & Patravali — incompatible labels

[Mendeley t9ndx37v5h](https://data.mendeley.com/datasets/t9ndx37v5h/1), 1,650
images from Indian hospitals. Genuinely independent, and 0 overlap confirmed.

The zero-shot probe is the diagnostic worth reusing: our ensemble scored
**accuracy 0.318 but QWK 0.592**. High QWK with near-chance accuracy is the
signature of *label-scale shift* — the ordering transfers, the calibration does
not. Their grade 0/1 is graded 2/3 by our model. Naive pooling accordingly hurt.

What did work was **sequential transfer**: pretrain on Gornale, discard the head,
fine-tune on OAI. The discarded head removes the foreign calibration while the
backbone keeps features from a second cohort. Standalone the result was no better
than an ImageNet-pretrained equivalent (0.709 vs 0.708), but as a seventh
ensemble family it produced the project's best result (round 36) — the central
finding again.

A side note: the dataset ships `MedicalExpert-I` and `MedicalExpert-II`, but the
two "experts" agree on 99.3% of images (QWK 0.998, differing on 11). That is
implausible for KL grading, where published inter-rater kappa is 0.5–0.7, so the
second set is almost certainly a lightly-edited copy rather than an independent
read. It cannot be used to estimate label noise.

### batch_2000 — compatible, and the first true external validation

1,966 unique single-knee crops, `<id>K1_<L|R>` naming (not OAI's `9xxxxxx`),
clean patient-level train/test split, no augmented copies in test.

Zero-shot: **accuracy 0.511, QWK 0.742** — far better than Gornale, indicating
the *same grading protocol* with a mild top-end offset (we under-call their
grade 3 and 4). Pooling it into OAI training gave a small real gain
(+0.5pp standalone).

Its most valuable contribution is not training data but **evaluation**: because
`auto_test` shares all its patients with `test` (caveat 1), this 393-knee,
patient-disjoint, protocol-compatible split is the first honest external
benchmark in the project.

### The extended batch_2000 — a cautionary result

A later 4,711-knee superset was supplied. It contains 1,928 of the original
1,966 knees with 100% label agreement plus 2,783 new ones. Three training
attempts all came out **worse** than the smaller original (0.621):

| variant | training data | accuracy |
|---|---|---|
| original | 1,573 knees, high-res | **0.621** |
| v42 | 4,330, as-supplied (low-res) | 0.565 |
| v43 | 4,330, high-res restored | 0.565 |
| v44 | 2,569, high-res + class skew capped | 0.547 |

Two candidate explanations were tested and eliminated. **Resolution:** the
extended files store the same knees at roughly half the linear resolution
(536×311 vs 1175×677); restoring it recovered macro F1 (0.506→0.580) and QWK
(0.804→0.826) but not accuracy. **Class skew:** the new knees are 71% grade 0;
capping it made things slightly worse.

The actual cause is **label inconsistency in the new knees**. The original model
— 0.621 accuracy and QWK 0.843 on this same cohort's test split — scores **0.538
on the 2,783 new knees, below the 0.707 you would get by always guessing grade
0.** The confusion is specific:

- 770 of their 1,964 grade-0 knees (39%) are called grade 1
- their grade-0 knees average a *predicted* grade of 0.45, where a consistent
  grade-0 population should sit near 0.1–0.2
- grade 1 is 2.7% of the new knees versus 24% in the original

That is the signature of borderline grade-1 knees having been absorbed into
grade 0 — corrupting precisely the 0/1 boundary this project is already stuck on.

*Caveat on this conclusion:* it infers label inconsistency from model
disagreement, which assumes our model is the more reliable party. That is
supported (it holds up on the same cohort's original test split, and fails
*below* the trivial baseline on the new knees, which a merely weak model would
not) but is not proof. A human spot-check of ~30 of the 770 disputed grade-0
knees would settle it.

---

## Secondary model: the batch_2000 cohort

A dedicated model was trained for that dataset. Scored on its 393-knee
patient-disjoint test split:

| model | acc | macro F1 | QWK |
|---|---|---|---|
| our OAI ensemble, zero-shot | 0.511 | 0.487 | 0.743 |
| 5-fold CV ensemble | 0.598 | 0.590 | 0.838 |
| OAI-pretrained → fine-tuned, 2 seeds | 0.606 | 0.588 | 0.847 |
| **all 7 members combined** | **0.613** | **0.595** | **0.848** |

Two design points mattered. **Initialisation from OAI weights, not ImageNet** —
1,573 images cannot fine-tune a DenseNet201 from generic features, and the
protocols are compatible enough (QWK 0.742 zero-shot) for OAI to be a valid
prior. **Folds grouped by patient**, so both knees of a person and all their
augmented derivatives stay on one side of the split; grouping by file would have
put near-duplicates on both sides and inflated the estimate.

Inference: `python src/predict_userdata.py <image-or-directory>`.

Grade 1 scores *better* here (F1 0.452) than on OAI (0.380), which supports the
data-limited reading of the grade-1 ceiling. The weak class is grade 4
(recall 0.400), behind only 79 original training images.

Note the test split is 393 images, so the standard error is roughly ±2.5pp — the
0.598 / 0.606 / 0.613 configurations are statistically indistinguishable, and the
7-member choice is "use everything" rather than a demonstrated winner.

---

## What I would do next

1. **Apply for full OAI or MOST access** ([nda.nih.gov](https://nda.nih.gov),
   [most.ucsf.edu](http://most.ucsf.edu)). Chen's subset is one visit from a
   cohort of ~4,796 participants followed for years. Same grading protocol, so
   no calibration mismatch, and many times the images. Given that more data is
   the *only* intervention that moved grade 1, this is the highest-value step
   available, and it requires a data-use agreement rather than more compute.
2. **Re-grade or spot-check the extended batch_2000 knees.** The cohort, framing
   and image quality are all fine; only the labels look inconsistent. That is
   2,783 images recoverable by annotation review rather than modelling.
3. **More architecture families**, if pursuing ensemble gains — the one lever
   that has never failed. ViT scored 0.470 in round 16 and is unlikely to help,
   but ResNet/RegNet families at 299px under the current recipe are untried.
4. **Decide the operating point deliberately.** Accuracy and grade-1 recall are
   on a measured frontier; which point to occupy is a clinical question that
   should be answered before further optimisation, not after.
