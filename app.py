from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Li_S_Battery_Thermal_Failure_Dataset.csv"

FEATURES = [
    "Temp_Sensor_1",
    "Temp_Sensor_2",
    "Temp_Sensor_3",
    "Ambient_Temp",
    "Charge_Rate",
    "Discharge_Rate",
]
TARGET = "Failure_Label"
CONDITION_COL = "Failure_Condition"


def train_model():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions) * 100, 1),
        "mae": round(mean_absolute_error(y_test, predictions), 2),
        "test_rows": int(len(y_test)),
    }

    condition_map = {
        int(row[TARGET]): str(row[CONDITION_COL])
        for _, row in data[[TARGET, CONDITION_COL]].drop_duplicates().iterrows()
    }

    # Use observed dataset ranges to constrain the browser controls.
    ranges = {}
    for feature in FEATURES:
        col = data[feature]
        ranges[feature] = {
            "min": round(float(col.min()), 1),
            "max": round(float(col.max()), 1),
            "mean": round(float(col.median()), 1),
            "step": 0.1,
        }

    corr_cols = FEATURES + [TARGET]
    corr_df = data[corr_cols].corr().round(2)
    correlation_matrix = {
        "labels": corr_cols,
        "rows": [
            {
                "label": row_label,
                "values": [float(corr_df.loc[row_label, col_label]) for col_label in corr_cols],
            }
            for row_label in corr_cols
        ],
    }

    importance = sorted(
        [
            {"name": name, "value": round(float(value) * 100, 1)}
            for name, value in zip(FEATURES, model.feature_importances_)
        ],
        key=lambda item: item["value"],
        reverse=True,
    )
    importance_map = {item["name"]: item["value"] for item in importance}

    safe_df = data[data[TARGET] == 0]
    safe_bounds = {
        feature: {
            "safe_max": round(float(safe_df[feature].max()), 1),
            "safe_target": round(float(safe_df[feature].median()), 1),
        }
        for feature in FEATURES
    }
    return (
        model,
        ranges,
        metrics,
        importance,
        importance_map,
        safe_bounds,
        condition_map,
        correlation_matrix,
        len(data),
    )


(
    model,
    feature_ranges,
    model_metrics,
    feature_importance,
    importance_map,
    safe_bounds,
    condition_map,
    correlation_matrix,
    dataset_rows,
) = train_model()


def build_recommendation(prediction, values):
    """Build real-time parameter reduction recommendations to return to Normal (0)."""
    if prediction == 0:
        return {
            "status": "safe",
            "title": "Safe operating state",
            "summary": "All telemetry parameters are within Normal limits.",
            "actions": [],
        }

    # Prioritize parameters exceeding the safe Normal maximum; fall back to median if none exceed max.
    flagged = [f for f in FEATURES if values[f] > safe_bounds[f]["safe_max"]]
    use_median = False
    if not flagged:
        flagged = [f for f in FEATURES if values[f] > safe_bounds[f]["safe_target"]]
        use_median = True

    actions = []
    for feature in flagged:
        bounds = safe_bounds[feature]
        threshold = bounds["safe_target"] if use_median else bounds["safe_max"]
        reduce_by = round(max(0.1, values[feature] - threshold), 1)
        unit = "C" if "Rate" in feature else "°C"
        if "Temp_Sensor" in feature:
            verb = f"Engage cooling to drop below {threshold}{unit}"
        elif feature == "Ambient_Temp":
            verb = f"Increase ventilation/cooling below {threshold}{unit}"
        elif feature == "Charge_Rate":
            verb = f"Derate charge current below {threshold}{unit}"
        else:
            verb = f"Reduce discharge load below {threshold}{unit}"

        actions.append({
            "feature": feature.replace("_", " "),
            "current": round(values[feature], 1),
            "target": threshold,
            "reduce_by": reduce_by,
            "unit": unit,
            "importance": importance_map.get(feature, 0.0),
            "action": verb,
        })

    actions.sort(key=lambda item: (item["importance"], item["reduce_by"]), reverse=True)

    if prediction == 2:
        return {
            "status": "critical",
            "title": "CRITICAL: Thermal Runaway Prevention",
            "summary": "Immediate intervention needed — reduce these parameters now to prevent failure:",
            "actions": actions,
        }
    return {
        "status": "warning",
        "title": "WARNING: Overheat Mitigation",
        "summary": "Reduce the following parameters to return to Normal (0) operation:",
        "actions": actions,
    }


@app.get("/")
def index():
    return render_template(
        "index.html",
        features=FEATURES,
        ranges=feature_ranges,
        metrics=model_metrics,
        importance=feature_importance,
        correlation_matrix=correlation_matrix,
        dataset_rows=dataset_rows,
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or request.form
    try:
        values = {feature: float(payload[feature]) for feature in FEATURES}
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please provide a valid value for every input."}), 400

    for feature, value in values.items():
        low = feature_ranges[feature]["min"]
        high = feature_ranges[feature]["max"]
        if not low <= value <= high:
            return jsonify({
                "error": f"{feature} must be between {low:.2f} and {high:.2f}."
            }), 400

    row = pd.DataFrame([values], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    classes = model.classes_
    confidence = float(max(probabilities) * 100)

    # Return the most likely class probabilities for the small breakdown.
    ranked = sorted(
        [
            {
                "label": int(label),
                "condition": condition_map.get(int(label), str(label)),
                "probability": round(float(prob) * 100, 1),
            }
            for label, prob in zip(classes, probabilities)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )[:5]

    return jsonify({
        "prediction": prediction,
        "condition": condition_map.get(prediction, str(prediction)),
        "confidence": round(confidence, 1),
        "alternatives": ranked,
        "recommendation": build_recommendation(prediction, values),
    })


if __name__ == "__main__":
    app.run(debug=True)
