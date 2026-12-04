from pathlib import Path
import hashlib
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "Logistic Regression": "models/final_selected_model.joblib",
    "Decision Tree": "models/decision_tree_optimized.joblib",
    "KNN": "models/knn_optimized.joblib",
}

def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def verify_artifacts():
    manifest = read_json("application/model_manifest.json")["sha256"]
    original = read_json("docs/reproducibility.json")
    if manifest["data/" + original["dataset_filename"]] != original["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from original research record.")
    if manifest[MODELS["Logistic Regression"]] != original["final_model_sha256"]:
        raise ValueError("Final model manifest differs from original research record.")
    for path, expected in manifest.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Artifact checksum mismatch: " + path)
    return manifest

def load_verified():
    manifest = verify_artifacts()
    original = read_json("docs/reproducibility.json")
    schema = read_json("application/input_schema.json")
    features = original["selected_features"]
    if list(schema) != features:
        raise ValueError("Input schema does not match training feature order.")
    dataset = pd.read_csv(ROOT / "data" / original["dataset_filename"])
    if dataset.shape != (1470, 35):
        raise ValueError("Unexpected dataset dimensions.")
    models = {}
    for name, path in MODELS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(ROOT / path)
        check_is_fitted(model)
        if list(model.feature_names_in_) != features or list(model.classes_) != [0, 1]:
            raise ValueError("Training schema mismatch: " + name)
        models[name] = model
    y = dataset["Attrition"].map({"No": 0, "Yes": 1})
    _, X_test, _, y_test = train_test_split(dataset[features], y, test_size=.2,
        stratify=y, random_state=original["random_state"])
    recorded = read_json("results/final_evaluation_report.json")
    evaluations = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        metrics = {"Accuracy": accuracy_score(y_test, pred),
                   "Precision": precision_score(y_test, pred, zero_division=0),
                   "Recall": recall_score(y_test, pred, zero_division=0),
                   "F1-score": f1_score(y_test, pred, zero_division=0),
                   "Balanced Accuracy": balanced_accuracy_score(y_test, pred),
                   "Specificity": tn / (tn + fp),
                   "ROC-AUC": roc_auc_score(y_test, prob),
                   "Average Precision": average_precision_score(y_test, prob)}
        evaluations[name] = {"metrics": metrics, "matrix": [[int(tn),int(fp)],[int(fn),int(tp)]]}
    final = evaluations["Logistic Regression"]
    for metric, expected in recorded["metrics"].items():
        if not np.isclose(final["metrics"][metric], expected, rtol=0, atol=1e-9):
            raise ValueError("Original holdout metric mismatch: " + metric)
    cm = recorded["confusion_matrix"]
    if final["matrix"] != [[cm["true_negative"],cm["false_positive"]],[cm["false_negative"],cm["true_positive"]]]:
        raise ValueError("Original confusion matrix mismatch.")
    return dataset, schema, models, evaluations, manifest

def predict_profile(profile, schema, models):
    if set(profile) != set(schema):
        raise ValueError("All 27 features are required.")
    values = {}
    for name, spec in schema.items():
        value = profile[name]
        if spec["type"] == "categorical":
            if value not in spec["options"]:
                raise ValueError("Invalid category: " + name)
        else:
            value = float(value)
            if not np.isfinite(value) or not spec["minimum"] <= value <= spec["maximum"]:
                raise ValueError("Outside training range: " + name)
            if spec["integer"]:
                if not value.is_integer():
                    raise ValueError("Integer required: " + name)
                value = int(value)
        values[name] = value
    for name in ["YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]:
        if values[name] > values["YearsAtCompany"]:
            raise ValueError(name + " cannot exceed years at company.")
    if values["YearsAtCompany"] > values["TotalWorkingYears"]:
        raise ValueError("Years at company cannot exceed total working years.")
    row = pd.DataFrame([values], columns=list(schema))
    result = []
    for name, model in models.items():
        pred = int(model.predict(row)[0])
        prob = model.predict_proba(row)[0]
        if not np.isfinite(prob).all() or not np.isclose(prob.sum(), 1):
            raise ValueError("Invalid model scores.")
        result.append({"Model":name,"Prediction":"Attrition" if pred else "Retained",
                       "Attrition score":float(prob[1]),"Retained score":float(prob[0])})
    return pd.DataFrame(result)

if __name__ == "__main__":
    dataset, schema, models, evaluations, manifest = load_verified()
    print("Verified artifacts:", len(manifest))
    print(json.dumps(evaluations, indent=2))
    print(predict_profile({k:v["default"] for k,v in schema.items()}, schema, models))
