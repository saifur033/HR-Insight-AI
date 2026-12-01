# Technical Documentation

## Task

Supervised binary classification for employee
attrition prediction.

## Experimental configuration

- Training records: 1176
- Holdout records: 294
- Selected features: 27
- Random state: 42
- Validation: Stratified 5-Fold
- Primary selection metric: F1-score
- Secondary ranking metric: ROC-AUC

## Candidate classifiers

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors

A majority-class Dummy Classifier was used
as an evaluation baseline.

## Preprocessing

- Removal of constant variables and identifier.
- Fixed feature exclusion.
- Stratified 80:20 train-test split.
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- Integrated ColumnTransformer pipelines.

## Selected features

BusinessTravel, DailyRate, Department, DistanceFromHome, Education, EducationField, EnvironmentSatisfaction, HourlyRate, JobInvolvement, JobLevel, JobRole, JobSatisfaction, MonthlyIncome, MonthlyRate, NumCompaniesWorked, OverTime, PercentSalaryHike, PerformanceRating, RelationshipSatisfaction, StockOptionLevel, TotalWorkingYears, TrainingTimesLastYear, WorkLifeBalance, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager

## Excluded features

Age, Gender, MaritalStatus

## Recorded environment

- pandas: 2.2.3
- numpy: 2.4.6
- scipy: 1.16.3
- scikit-learn: 1.6.1
- joblib: 1.6.0
- matplotlib: 3.10.0
- seaborn: 0.13.2
- ipywidgets: 7.7.1
- Markdown: 3.11.2

## Verification scope

An independent Python subprocess reproduced
the saved-model holdout evaluation.

The existing recorded software environment
was reused. A full independent model retraining
and clean-environment execution were not performed.

## Public repository limitations

This export excludes the trained model binary,
raw dataset, private checkpoints, and internal logs.

The repository is a documented academic portfolio,
not a standalone production application.
