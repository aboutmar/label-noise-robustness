# label-noise-robustness

A small **preliminary** experiment on how synthetic training-label noise affects tabular classifiers.

## Research Question

As the fraction of flipped **training** labels rises (0%, 5%, 10%, 20%), how do the following change on a clean test set?

1. Discrimination (ROC-AUC)
2. Probabilistic accuracy and calibration (Brier score)
3. Agreement between Logistic Regression and Random Forest

Does fixed label smoothing change the picture for Logistic Regression?

## Dataset

Breast Cancer Wisconsin (Diagnostic): 569 samples, 30 numeric features, binary target (0 = malignant, 1 = benign). It is loaded from scikit-learn's bundled copy. If that fails, the notebook reads `data/breast_cancer.csv`.

**Noise is injected ONLY in the training split, never in the test split.**

## Methodology

- **Split:** one stratified 70/30 train/test split with `random_state=42`, made before any fitting or noise injection.
- **Leakage control:** feature scaling is fitted on training features only, inside a pipeline. No hyperparameter is tuned.
- **Noise:** `floor(rate × n_train)` training labels are chosen uniformly without replacement and flipped. Within a noise seed the flipped sets are nested (the 5% set is part of the 10% set).
- **Repeats:** 20 noise seeds. The split and model seeds stay fixed, so the spread reflects which labels were flipped.
- **Models:**
  - Logistic Regression (`C=1.0`, standardized features)
  - Random Forest (300 trees, `min_samples_leaf=1`)
  - Logistic Regression with label smoothing (`ε=0.1`, fixed in advance), implemented with duplicated, weighted samples
- **Metrics:**
  - ROC-AUC and Brier score against clean test labels
  - LR vs. RF agreement: Cohen's κ and raw agreement at a 0.5 threshold, plus mean absolute probability difference

The Brier score mixes calibration with discrimination, so it is not a pure calibration measure.

## Preliminary Results

[TBD — run notebook]

## Limitations

- Uniform random flips do not model systematic, class-conditional or instance-dependent noise, or human annotation bias.
- The sample is small (171 test samples), from one dataset that is comparatively easy to classify.
- There is a single train/test split. The reported standard deviation covers noise seeds only, not sampling uncertainty.
- The original labels are treated as ground truth, although they may contain errors.
- There is no hyperparameter tuning, so the results do not rank the model families in general.
- No reliability diagrams or calibration-specific decomposition are included.
- The scope is preliminary. No significance testing or general claims.

## How to reproduce

Requires Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace label_noise_robustness.ipynb
```

The run saves `figures/noise_degradation.png` and prints the summary table. Exact values may differ slightly across library versions or platforms.
