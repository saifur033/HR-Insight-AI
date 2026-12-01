
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

with open(APP_DIR / "input_schema.json", encoding="utf-8") as file:
    input_schema = json.load(file)

selected_features = list(input_schema.keys())

with open(
    PROJECT_DIR / "05_Results" / "final_model_selection.json",
    encoding="utf-8"
) as file:
    selection_report = json.load(file)

selected_model_name = selection_report["selected_model"]

prediction_model = joblib.load(
    PROJECT_DIR / "03_Models" / "final_selected_model.joblib"
)


def validate_employee_input(employee):

    expected = set(selected_features)
    received = set(employee.keys())

    if expected != received:

        raise ValueError(
            f"Missing: {expected - received}; "
            f"Unexpected: {received - expected}"
        )

    validated = {}

    for feature in selected_features:

        specification = input_schema[feature]
        value = employee[feature]

        if specification["type"] == "numerical":

            try:

                value = float(value)

            except (TypeError, ValueError):

                raise ValueError(
                    f"{feature} requires a numerical value."
                )

            if not np.isfinite(value):

                raise ValueError(
                    f"Invalid value for {feature}."
                )

            if not (
                specification["minimum"]
                <= value
                <= specification["maximum"]
            ):

                raise ValueError(
                    f"{feature} is outside the "
                    "observed training range."
                )

            if specification["integer"]:

                if not value.is_integer():

                    raise ValueError(
                        f"{feature} requires an integer."
                    )

                value = int(value)

        else:

            if value not in specification["options"]:

                raise ValueError(
                    f"Invalid category for {feature}."
                )

        validated[feature] = value

    return pd.DataFrame(
        [validated],
        columns=selected_features
    )


def predict_employee(employee):

    input_data = validate_employee_input(
        employee
    )

    predicted_class = int(
        prediction_model.predict(input_data)[0]
    )

    probabilities = prediction_model.predict_proba(
        input_data
    )[0]

    probability_map = {
        int(label): float(probability)
        for label, probability in zip(
            prediction_model.classes_,
            probabilities
        )
    }

    assert predicted_class in [0, 1]

    assert np.isfinite(
        list(probability_map.values())
    ).all()

    assert all(
        0 <= score <= 1
        for score in probability_map.values()
    )

    assert np.isclose(
        sum(probability_map.values()),
        1.0
    )

    return {
        "Predicted_Class": predicted_class,
        "Prediction": (
            "Attrition"
            if predicted_class == 1
            else "Retained"
        ),
        "Retained_Score": probability_map[0],
        "Attrition_Score": probability_map[1],
        "Model": selected_model_name
    }
