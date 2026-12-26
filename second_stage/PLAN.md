Fixed 2026-12-26T10:08:25+00:00, before the new networks were applied to any test image.
Primary model: unweighted mean of softmax probabilities of cnl_ord (5 folds) and eff_ord (5 folds), with horizontal-flip averaging. Argmax decision.
Primary comparison: accuracy on the 1,656 test images against the retrained F1-F7 ensemble (exact McNemar; patient bootstrap).
Secondary only: each architecture alone; mean of the primary model and the F1-F7 ensemble; auto_test.
Chosen on 6,604 out-of-fold predictions (blend.py).
