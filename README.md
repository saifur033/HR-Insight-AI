<div align="center">

# HR Insight AI

### Employee Attrition Prediction Using Machine Learning

**Machine Learning | People Analytics | Predictive Modeling**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Project](https://img.shields.io/badge/Project-Academic-0F766E?style=flat-square)

MSc in Artificial Intelligence and Machine Learning

East West University | AIML503

</div>

---

## Project Overview

HR Insight AI is an academic machine learning project
investigating employee attrition patterns through
supervised binary classification.

The study compares Logistic Regression, Decision
Tree, and K-Nearest Neighbors using consistent
preprocessing, stratified cross-validation, and
hyperparameter optimization.

## Research Objectives

- Explore employee attrition patterns.
- Compare three classification algorithms.
- Evaluate minority-class prediction performance.
- Optimize model hyperparameters using training data.
- Assess final holdout performance and uncertainty.
- Demonstrate an academic prediction prototype.
- Verify saved-model evaluation consistency.

## Dataset Overview

| Component | Value |
|---|---:|
| Employee records | 1,470 |
| Original variables | 35 |
| Retained records | 1,233 |
| Attrition records | 237 |
| Attrition prevalence | 16.12% |
| Selected features | 27 |
| Training records | 1,176 |
| Holdout records | 294 |

Dataset source: [IBM HR Analytics on Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

The records are fictional and intended for academic
analysis.

## Machine Learning Methodology

```mermaid
flowchart TD
    A[IBM HR Analytics Dataset] --> B[Data Validation and Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Stratified Train-Test Split]
    D --> E[Training Partition]
    D --> F[Reserved Holdout]
    E --> G[Feature Exclusion and Preprocessing]
    G --> H[LR / Decision Tree / KNN]
    H --> I[Stratified 5-Fold CV]
    I --> J[GridSearchCV and Model Selection]
    J --> K[Final Holdout Evaluation]
    F --> L[Apply Same Feature Exclusion]
    L --> K
    K --> M[Saved-Model Verification]
```

Preprocessing was fitted using the relevant training
observations within each pipeline.

Full-dataset exploratory analysis was conducted before
splitting and is an acknowledged limitation.

## Selected Model

**Logistic Regression (Optimized)**

Selection criterion: Mean cross-validation F1-score,
with ROC-AUC used as a secondary ranking criterion.

- Mean CV F1-score: 0.5451
- Mean CV ROC-AUC: 0.8348

## Final Experimental Results

| Metric | Selected Model | Majority-Class Baseline |
|---|---:|---:|
| Accuracy | 0.8639 | 0.8401 |
| Precision | 0.6522 | 0.0000 |
| Recall | 0.3191 | 0.0000 |
| F1-score | 0.4286 | 0.0000 |
| Balanced Accuracy | 0.6434 | 0.5000 |
| Specificity | 0.9676 | 1.0000 |
| ROC-AUC | 0.7882 | 0.5000 |
| Average Precision | 0.5556 | 0.1599 |

Overall accuracy was **86.39%**.

Positive-class recall was **31.91%**.

The selected classifier correctly identified
15 of 47 actual attrition records.

The false negative rate of 68.09%
demonstrates why accuracy alone is insufficient for
imbalanced classification.

## Visual Analytics

### HR Analytics Dashboard

![HR Analytics Dashboard](visualizations/04_Dashboard/hr_analytics_dashboard.png)

### Research Methodology

![Research Methodology](visualizations/02_Methodology/research_framework.png)

### Employee Attrition Distribution

![Employee Attrition Distribution](visualizations/01_EDA/class_distribution.png)

### Cross-Validation Model Comparison

![Cross-Validation Model Comparison](visualizations/03_Model_Performance/cv_model_comparison.png)

### Final Model Performance

![Final Model Performance](visualizations/03_Model_Performance/final_model_comparison.png)

### Confusion Matrix

![Confusion Matrix](visualizations/03_Model_Performance/confusion_matrix.png)

### ROC and Precision-Recall Analysis

![ROC and Precision-Recall Analysis](visualizations/03_Model_Performance/roc_pr_curves.png)

### Statistical Confidence Intervals

![Statistical Confidence Intervals](visualizations/03_Model_Performance/confidence_intervals.png)


[Explore all available research visualizations](visualizations/)

## Technical Highlights

- Structured data cleaning.
- Feature preprocessing with ColumnTransformer.
- Numerical standardization and categorical encoding.
- Stratified five-fold cross-validation.
- Grid-based hyperparameter optimization.
- Majority-class baseline comparison.
- ROC and precision-recall evaluation.
- Bootstrap confidence intervals.
- Independent saved-model metric verification.

## Technologies

Python, Pandas, NumPy, Scikit-learn,
Matplotlib, Seaborn, Joblib and Google Colab.

## Project Resources

- [Model Card](MODEL_CARD.md)
- [Dataset Documentation](data/README.md)
- [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)
- [Final Evaluation Results](results/final_metrics.csv)
- [References](docs/REFERENCES.md)
- [Research Notebook](notebooks/HR_Insight_AI.ipynb)
- [Prediction Application](application/README.md)

## Environment Setup

```bash
pip install -r requirements.txt
```

This installs the listed research dependencies.
It does not reproduce the entire project automatically.

The notebook originated in Google Colab and may
require path adjustments and private project
artifacts before execution.

Raw data and trained model binaries are excluded
from this public package. Consequently, the
repository is not a standalone runnable deployment.

## Research Limitations

This academic case study uses fictional employee
records and a single reserved holdout partition.

The model has not been externally validated.
Probability calibration and comprehensive fairness
assessment have not been established.

Independent verification reproduced evaluation of
the existing model, not a complete retraining
experiment in a fresh environment.

## Responsible AI

The prediction prototype is intended for educational
purposes only. It must not be used as a standalone
basis for employment-related decisions.

## Data and Code Availability

The original dataset is available from Kaggle.
Available source code, research figures, and
aggregate results are documented in this repository.

## Acknowledgment

This project was developed as part of the MSc
Artificial Intelligence and Machine Learning
academic program at East West University.

## References

See [References](docs/REFERENCES.md).

---

*HR Insight AI - Academic Machine Learning Project*
