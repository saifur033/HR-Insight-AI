# Model Card: HR Insight AI

## Model overview

- Model: Logistic Regression
- Configuration: Optimized
- Task: Binary classification
- Positive class: Employee attrition
- Training records: 1176
- Holdout records: 294
- Selected input features: 27

## Intended use

Academic machine learning experimentation
and HR analytics education.

## Evaluation

| Metric | Selected model | Dummy baseline |
|---|---:|---:|
| Accuracy | 0.8639 | 0.8401 |
| Precision | 0.6522 | 0.0000 |
| Recall | 0.3191 | 0.0000 |
| F1-score | 0.4286 | 0.0000 |
| Balanced Accuracy | 0.6434 | 0.5000 |
| Specificity | 0.9676 | 1.0000 |
| ROC-AUC | 0.7882 | 0.5000 |
| Average Precision | 0.5556 | 0.1599 |

## Confusion matrix

| Actual / Predicted | Retained | Attrition |
|---|---:|---:|
| Retained | 239 | 8 |
| Attrition | 32 | 15 |

## Minority-class performance

The classifier identified 15 of 47
actual attrition records.

Positive-class recall was 31.91%,
with a false negative rate of
68.09%.

Accuracy alone does not adequately represent
classification performance under class imbalance.

## Limitations

- Fictional employee dataset.
- Unequal target-class distribution.
- Full-dataset exploratory analysis before splitting.
- Potential cross-validation model-selection optimism.
- Single reserved holdout partition.
- No external or prospective validation.
- Prediction score calibration not established.
- Comprehensive fairness evaluation not performed.
- Saved-model verification is not complete
  training reproduction.

## Responsible use

The model must not be used as a standalone basis
for recruitment, promotion, termination, or other
employment decisions.

## Availability

The original trained model is maintained privately.
This repository provides aggregate evaluation
results, documentation, and available source code.
