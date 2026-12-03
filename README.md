<div align="center">

# HR Insight AI

### Employee Attrition Prediction Using Machine Learning

**Artificial Intelligence · Machine Learning · People Analytics**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab)

![Accuracy](https://img.shields.io/badge/Accuracy-86.39%25-0F766E)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.7882-blue)
![Dataset](https://img.shields.io/badge/Records-1470-orange)
![Models](https://img.shields.io/badge/Algorithms-3-purple)
![Visualizations](https://img.shields.io/badge/Visualizations-26-teal)

**MSc in Artificial Intelligence and Machine Learning**

East West University | AIML503

</div>

---

## Project Overview

HR Insight AI is an academic machine learning project that investigates employee attrition patterns through supervised binary classification and workforce analytics.

The project integrates exploratory data analysis, statistical analysis, feature preprocessing, classification, hyperparameter optimization, model evaluation, and an educational prediction prototype.

The research compares three established machine learning algorithms and evaluates their ability to identify employee attrition patterns within an imbalanced fictional workforce dataset.

## HR Analytics Dashboard

![HR Analytics Dashboard](visualizations/04_Dashboard/hr_analytics_dashboard.png)

## Research Objectives

- Identify patterns associated with employee attrition.
- Examine workforce characteristics through exploratory analysis.
- Compare multiple classification algorithms.
- Address the challenges of imbalanced classification.
- Optimize classifier hyperparameters.
- Evaluate predictive performance using multiple metrics.
- Quantify statistical uncertainty.
- Develop an educational employee attrition prediction prototype.
- Verify saved-model evaluation consistency.

## Dataset Overview

| Characteristic | Value |
|---|---:|
| Total employee records | 1,470 |
| Original variables | 35 |
| Cleaned variables | 31 |
| Selected input features | 27 |
| Numerical features | 22 |
| Categorical features | 5 |
| Retained records | 1,233 |
| Attrition records | 237 |
| Attrition prevalence | 16.12% |
| Training records | 1,176 |
| Holdout records | 294 |
| Training ratio | 80% |
| Testing ratio | 20% |
| Random state | 42 |

**Dataset:** IBM HR Analytics Employee Attrition & Performance

**Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

The dataset contains fictional workforce records.

Both the original and cleaned datasets are included in the repository.

[Explore Dataset Files](data/)

### Class Distribution

![Class Distribution](visualizations/01_EDA/class_distribution.png)

## Hypothesis Testing

An exploratory Pearson chi-square test of independence (without continuity correction) examines the association between overtime and employee attrition.

- **H0:** Overtime and attrition are independent.
- **H1:** Overtime and attrition are associated.
- **Significance level:** 0.05.

| Overtime | Retained | Attrition | Total |
|---|---:|---:|---:|
| No | 944 | 110 | 1,054 |
| Yes | 289 | 127 | 416 |
| Total | 1,233 | 237 | 1,470 |

| Statistical measure | Result |
|---|---:|
| Pearson chi-square | 89.043879 |
| Degrees of freedom | 1 |
| p-value | 3.8615 × 10⁻²¹ |
| Cramér's V | 0.246118 |
| Decision | Reject H0 |

The dataset shows a statistically significant association between overtime and attrition. This full-dataset exploratory analysis does not establish causation and was not used for model selection.

[View hypothesis testing results (CSV)](results/hypothesis_test.csv)

## Exploratory Data Analysis

### Department-wise Attrition

![Department Attrition](visualizations/01_EDA/department_attrition.png)

| Department | Attrition prevalence |
|---|---:|
| Sales | 20.63% |
| Human Resources | 19.05% |
| Research & Development | 13.84% |

### Overtime and Employee Attrition

![Overtime Attrition](visualizations/01_EDA/overtime_attrition.png)

Attrition prevalence among overtime records was 30.53%, compared with 10.44% among non-overtime records.

### Monthly Income Analysis

![Monthly Income](visualizations/01_EDA/monthly_income.png)

The median monthly income was 3,202 among attrition records and 5,204 among retained records.

These findings describe observed associations and do not establish causal relationships.

### Feature Correlation Analysis

![Correlation Heatmap](visualizations/01_EDA/correlation_heatmap.png)

## Machine Learning Methodology

```mermaid
flowchart TD
    A[IBM HR Analytics Dataset] --> B[Data Validation and Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Stratified Train-Test Split]
    D --> E[Training Partition]
    D --> F[Reserved Holdout]
    E --> G[Fixed Feature Exclusion]
    F --> H[Same Feature Exclusion]
    G --> I[Preprocessing Pipeline]
    I --> J[Logistic Regression]
    I --> K[Decision Tree]
    I --> L[K-Nearest Neighbors]
    J --> M[Stratified Five-Fold CV]
    K --> M
    L --> M
    M --> N[GridSearchCV Optimization]
    N --> O[Final Model Selection]
    O --> P[Holdout Evaluation]
    H --> P
    P --> Q[Saved-Model Verification]
    Q --> R[Prediction Prototype]
```

## Data Preprocessing

The preprocessing workflow includes:

- Missing-value and duplicate checks
- Constant feature removal
- Employee identifier removal
- Binary target encoding
- Stratified dataset partitioning
- Fixed demographic feature exclusion
- Numerical standardization
- Categorical one-hot encoding
- ColumnTransformer integration
- Classification pipelines

Age, Gender, and MaritalStatus were excluded from the predictive input features. This does not independently establish demographic fairness.

![Preprocessing Pipeline](visualizations/02_Methodology/preprocessing_pipeline.png)

## Classification Algorithms

| Algorithm | Approach |
|---|---|
| Logistic Regression | Linear probabilistic classification |
| Decision Tree | Recursive feature-based partitioning |
| K-Nearest Neighbors | Distance-based classification |
| Dummy Classifier | Majority-class evaluation baseline |

### Decision Tree Structure

![Decision Tree](visualizations/03_Model_Performance/decision_tree.png)

### Decision Tree Feature Importance

![Feature Importance](visualizations/03_Model_Performance/tree_feature_importance.png)

Feature importance represents the baseline Decision Tree model and does not establish causal effects.

## Cross-Validation

Stratified five-fold cross-validation was performed using the training partition.

Preprocessing was fitted within the corresponding training folds to avoid using validation observations during preprocessing estimation.

![Cross Validation](visualizations/02_Methodology/cross_validation.png)

### Baseline Classifier Comparison

| Model | Accuracy | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.757 | 0.737 | 0.495 | 0.827 |
| Decision Tree | 0.698 | 0.526 | 0.361 | 0.666 |
| K-Nearest Neighbors | 0.849 | 0.137 | 0.225 | 0.657 |

Values represent mean cross-validation performance rounded to three decimal places.

![Model Comparison](visualizations/03_Model_Performance/cv_model_comparison.png)

## Hyperparameter Optimization

GridSearchCV was used for training-only hyperparameter optimization.

| Algorithm | Parameter combinations |
|---|---:|
| Logistic Regression | 8 |
| Decision Tree | 24 |
| K-Nearest Neighbors | 20 |
| Total | 52 |

A total of 260 candidate cross-validation fits were evaluated, excluding subsequent estimator refits.

![Hyperparameter Optimization](visualizations/03_Model_Performance/hyperparameter_optimization.png)

## Final Model Selection

**Selected classifier: Optimized Logistic Regression**

| Parameter | Value |
|---|---|
| C | 10 |
| Solver | lbfgs |
| Maximum iterations | 1000 |
| Class weight | None |
| Primary selection metric | F1-score |
| Secondary ranking metric | ROC-AUC |
| Mean CV F1-score | 0.5451 |
| Mean CV ROC-AUC | 0.8348 |

![Model Selection](visualizations/02_Methodology/model_selection.png)

## Final Experimental Results

The selected model was evaluated on 294 reserved holdout records.

| Metric | Selected Model | Dummy Baseline |
|---|---:|---:|
| Accuracy | 0.8639 | 0.8401 |
| Precision | 0.6522 | 0.0000 |
| Recall | 0.3191 | 0.0000 |
| F1-score | 0.4286 | 0.0000 |
| Balanced Accuracy | 0.6434 | 0.5000 |
| Specificity | 0.9676 | 1.0000 |
| ROC-AUC | 0.7882 | 0.5000 |
| Average Precision | 0.5556 | 0.1599 |

![Final Model Performance](visualizations/03_Model_Performance/final_model_comparison.png)

### Confusion Matrix

![Confusion Matrix](visualizations/03_Model_Performance/confusion_matrix.png)

| Prediction outcome | Count |
|---|---:|
| True Negative | 239 |
| False Positive | 8 |
| False Negative | 32 |
| True Positive | 15 |
| Correct predictions | 254 |
| Incorrect predictions | 40 |

### Key Findings

- Overall accuracy: 86.39%.
- Positive-class precision: 65.22%.
- Positive-class recall: 31.91%.
- The model identified 15 of 47 actual attrition cases.
- The false negative rate was 68.09%.
- Accuracy alone is insufficient for evaluating imbalanced classification.

## ROC and Precision-Recall Analysis

![ROC and Precision Recall](visualizations/03_Model_Performance/roc_pr_curves.png)

The selected model achieved a ROC-AUC of 0.7882 and Average Precision of 0.5556.

These metrics provide complementary information about classification ranking and minority-class prediction performance.

## Statistical Confidence Intervals

The evaluation included 2,000 stratified bootstrap resamples.

| Metric | Estimate | Lower 95% | Upper 95% |
|---|---:|---:|---:|
| Accuracy | 0.8639 | 0.8333 | 0.8912 |
| F1-score | 0.4286 | 0.2812 | 0.5714 |
| ROC-AUC | 0.7882 | 0.7051 | 0.8616 |
| Average Precision | 0.5556 | 0.4352 | 0.6798 |

![Confidence Intervals](visualizations/03_Model_Performance/confidence_intervals.png)

These intervals are conditional on the existing fitted model and observed holdout class counts.

## Prediction Application

An educational prediction prototype was developed to demonstrate inference using the saved classification pipeline.

### Application Features

- Employee feature validation
- Numerical range checking
- Categorical input validation
- Saved preprocessing pipeline
- Employee attrition classification
- Model-generated prediction scores

![Application Architecture](visualizations/05_Application/prediction_architecture.png)

[Explore Application Source Code](application/)

The prototype is intended for academic demonstration. Prediction scores have not been comprehensively calibrated.

## Saved Machine Learning Models

The repository includes baseline, optimized, and final selected model artifacts.

| Model file | Description |
|---|---|
| logistic_regression.joblib | Baseline Logistic Regression |
| decision_tree.joblib | Baseline Decision Tree |
| knn.joblib | Baseline KNN |
| logistic_regression_optimized.joblib | Optimized Logistic Regression |
| decision_tree_optimized.joblib | Optimized Decision Tree |
| knn_optimized.joblib | Optimized KNN |
| final_selected_model.joblib | Final selected prediction pipeline |

Some baseline artifacts may contain both the fitted model and training metadata.

Only load Joblib artifacts from trusted sources.

[Explore Saved Models](models/)

## Repository Structure

```text
HR-Insight-AI/
│
├── application/
│   ├── input_schema.json
│   ├── prediction_engine.py
│   ├── portfolio_prediction_engine.py
│   └── README.md
│
├── data/
│   ├── WA_Fn-UseC_-HR-Employee-Attrition.csv
│   ├── cleaned_data.csv
│   └── README.md
│
├── docs/
│   ├── REFERENCES.md
│   ├── reproducibility.json
│   └── TECHNICAL_DOCUMENTATION.md
│
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── logistic_regression_optimized.joblib
│   ├── decision_tree_optimized.joblib
│   ├── knn_optimized.joblib
│   ├── final_selected_model.joblib
│   └── README.md
│
├── notebooks/
│   ├── HR_Insight_AI.ipynb
│   └── README.md
│
├── results/
│   └── Experimental CSV and JSON files
│
├── visualizations/
│   ├── 01_EDA/
│   ├── 02_Methodology/
│   ├── 03_Model_Performance/
│   ├── 04_Dashboard/
│   └── 05_Application/
│
├── .gitignore
├── MODEL_CARD.md
├── README.md
└── requirements.txt
```

## Research Visualizations

The project contains 26 high-resolution research visualizations.

| Category | Images |
|---|---:|
| Exploratory Data Analysis | 7 |
| Research Methodology | 7 |
| Model Performance | 10 |
| HR Analytics Dashboard | 1 |
| Prediction Application | 1 |
| Total | 26 |

[Browse All Visualizations](visualizations/)

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Statistical Computing | SciPy |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Interactive Prototype | IPyWidgets |
| Development Environment | Google Colab |
| Documentation | Markdown, JSON |
| Version Control | Git, GitHub |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/saifur033/HR-Insight-AI.git

cd HR-Insight-AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Use the recorded Python and package versions documented in the reproducibility metadata where possible.

### 3. Explore the Research Notebook

Open the following notebook using Jupyter Notebook or Google Colab:

```text
notebooks/HR_Insight_AI.ipynb
```

The revised academic notebook contains 38 cells, including 18 Python code cells. It is designed to run from the repository root or notebooks directory, or in Colab with the original CSV uploaded. It contains the complete classification workflow without report, slide or repository-generation code. Generated artifacts are written to `run_outputs/`, separate from archived results. The academic source notebook ran successfully; the repository-specific path adaptation has not yet been independently executed. Public notebook outputs are cleared.

### 4. Explore the Prediction Application

The saved model, prediction engine, and input schema are included in the repository.

Application paths and dependency compatibility must be checked before executing inference in a different environment.

A standalone execution test of the current GitHub repository has not yet been completed.

## Reproducibility and Validation

The original academic project recorded:

- Dataset SHA-256 fingerprint
- Saved-model SHA-256 fingerprint
- Software environment versions
- Experimental configuration
- Feature selection details
- Final model parameters
- Evaluation results

An independent Python subprocess reproduced the recorded saved-model evaluation in the existing research environment.

The revised academic source notebook was also executed against the original dataset, reproducing the eight reported holdout metrics. This does not establish cross-environment reproducibility; the repository-specific path adaptation has not yet been independently executed.

![Reproducibility](visualizations/02_Methodology/reproducibility.png)

## Research Limitations

- Fictional workforce dataset
- Imbalanced target distribution
- Limited minority-class recall
- Full-dataset exploratory analysis before partitioning
- Potential model-selection optimism
- Single reserved holdout partition
- No external or prospective validation
- Probability calibration not established
- Comprehensive fairness assessment not performed
- Full clean-environment execution not verified

## Responsible AI

HR Insight AI is an academic research and educational project.

It must not be used as a standalone basis for recruitment, employee monitoring, promotion, termination, or other employment-related decisions.

The exclusion of selected demographic features does not guarantee fairness.

## Future Improvements

- Nested cross-validation
- Training-based threshold optimization
- Cost-sensitive classification
- Alternative imbalance-handling methods
- Probability calibration
- Model interpretability using SHAP
- Comprehensive fairness assessment
- External validation using authorized datasets
- Standalone application deployment

These are proposed future improvements, not completed project features.

## Project Resources

- [Main Machine Learning Notebook](notebooks/HR_Insight_AI.ipynb)
- [Dataset Files](data/)
- [Trained Models](models/)
- [Prediction Application](application/)
- [Experimental Results](results/)
- [Research Visualizations](visualizations/)
- [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)
- [Reproducibility Metadata](docs/reproducibility.json)
- [Model Card](MODEL_CARD.md)
- [Research References](docs/REFERENCES.md)

## Author

**Saifur Rahman**

MSc in Artificial Intelligence and Machine Learning  
East West University

Research interests:

Artificial Intelligence | Machine Learning | Data Analytics | People Analytics

[GitHub Profile](https://github.com/saifur033)

## Data and Artifact Usage

The original dataset is available through Kaggle.

Dataset redistribution, trained-model sharing, and reuse of project materials remain subject to applicable permissions and institutional requirements.

## Acknowledgment

This project was developed as part of the MSc in Artificial Intelligence and Machine Learning program at East West University.

Course: AIML503 — Python Programming for AI and ML.

---

<div align="center">

### HR Insight AI

**Transforming Workforce Data into Analytical Insights**

Academic Research · Machine Learning · People Analytics

</div>
