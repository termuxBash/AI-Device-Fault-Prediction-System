# AI Device Fault Prediction System

> **Domain:** Consumer Electronics · **Category:** Predictive Maintenance, Machine Learning
>### **Live Demo:** https://agspit.pythonanywhere.com/

A machine learning-powered predictive maintenance web application that monitors consumer electronic device battery telemetry in real time, predicts impending thermal faults before unexpected failure occurs, and recommends actionable parameter adjustments to restore safe operation.

---

## 1. Problem Statement

Electronic devices fail unexpectedly due to undetected thermal stress, excessive charge/discharge rates, and adverse ambient conditions. In consumer electronics—where lithium-based batteries power smartphones, laptops, wearables, and portable hardware—sudden overheating or thermal runaway leads to degraded device lifespan, data loss, costly repairs, and severe safety hazards.

---

## 2. Objectives

- **Early Fault Detection:** Predict device health states—**Normal (`0`)**, **Overheat Alert (`1`)**, and **Thermal Runaway (`2`)**—from multi-sensor telemetry before catastrophic failure occurs.
- **Actionable Mitigation:** Go beyond passive alerts by generating prioritized, real-time parameter reduction recommendations (e.g., cooling targets, charge/discharge derating) to guide the device back to safe operating bounds.
- **Interpretable Analytics:** Provide transparency into model decisions through feature importance rankings, class probability breakdowns, and a feature-to-failure correlation matrix.
- **Interactive Monitoring Interface:** Deliver a lightweight web dashboard where engineers or users can simulate telemetry inputs and inspect predictions immediately.

---

## 3. Existing Methods & Limitations

| Existing Method | Description | Limitations |
| :--- | :--- | :--- |
| **Reactive Maintenance** | Repairing or replacing devices only after a fault or shutdown occurs. | Results in unexpected downtime, permanent hardware damage, and potential safety incidents. |
| **Scheduled / Preventive Maintenance** | Fixed-interval inspections or part replacements regardless of actual device health. | Inefficient for consumer electronics with varying usage patterns; cannot catch sudden thermal spikes between intervals. |
| **Static Threshold Alarms** | Simple rule-based triggers (e.g., alerting when a single temperature sensor exceeds a fixed limit). | Ignores multi-variable interactions (e.g., combined effects of ambient temperature, charge rate, and discharge rate), causing false positives or late warnings. |
| **Manual Telemetry Inspection** | Engineers reviewing raw sensor logs after an incident. | Time-consuming, unscalable, and lacks real-time predictive capability. |

---

## 4. Proposed Technique & Tools Used

### Proposed Technique

1. **Multi-Feature Telemetry Modeling:** Uses 6 real-time operational features (`Temp_Sensor_1`, `Temp_Sensor_2`, `Temp_Sensor_3`, `Ambient_Temp`, `Charge_Rate`, `Discharge_Rate`) from `Li_S_Battery_Thermal_Failure_Dataset.csv` (1,000 records: 700 Normal, 200 Overheat Alert, 100 Thermal Runaway).
2. **Ensemble Classification:** Trains a **Random Forest Classifier** (`n_estimators=500`, `max_features="sqrt"`, `min_samples_leaf=3`, stratified 80/20 train-test split) to classify device state into Normal (`0`), Overheat Alert (`1`), or Thermal Runaway (`2`) with class probability estimates.
3. **Prescriptive Mitigation Engine:** Compares incoming telemetry against safe `Normal` operating bounds (`safe_max` and `safe_target` medians) and ranks corrective actions by model feature importance and required parameter reduction.
4. **Interactive Web Dashboard:** Exposes a Flask REST API (`POST /predict`) and browser UI (`GET /`) displaying prediction confidence, top class probabilities, model accuracy/MAE metrics, feature importance, and a correlation matrix.

### Tools & Technologies Used

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3 |
| **Web Framework** | Flask (`>=3.0`) |
| **Data Processing** | pandas (`>=2.0`) |
| **Machine Learning** | scikit-learn (`>=1.3`) — `RandomForestClassifier`, `train_test_split`, `accuracy_score`, `mean_absolute_error` |
| **Frontend** | HTML (`templates/index.html`), CSS (`static/style.css`), JavaScript |
| **Dataset** | `Li_S_Battery_Thermal_Failure_Dataset.csv` |

---

## 5. Project Structure

```text
AI Device Fault Prediction System/
├── app.py                                  # Flask server, Random Forest training, /predict API & mitigation logic
├── Li_S_Battery_Thermal_Failure_Dataset.csv # Labeled thermal telemetry dataset (1,000 rows)
├── requirements.txt                        # Python dependencies
├── static/
│   └── style.css                           # Dashboard styling
├── templates/
│   └── index.html                          # Interactive prediction & analytics UI
└── README.md
```

---

## 6. Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/termuxBash/AI-Device-Fault-Prediction-System
   cd AI-Device-Fault-Prediction-System
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```

4. **Open the dashboard:**
   Navigate to `http://127.0.0.1:5000` in your browser to adjust telemetry inputs, view fault predictions, and inspect mitigation recommendations.

---

## 7. API Routes & JSON Payloads

| Method & Route | Description | Request Payload | Response Payload |
| :--- | :--- | :--- | :--- |
| `GET /` | Serves the interactive prediction & analytics dashboard (`templates/index.html`). | None | HTML page hydrated with `features`, `ranges`, `metrics`, `importance`, `correlation_matrix`, and `dataset_rows`. |
| `POST /predict` | Predicts device fault state (`0`: Normal, `1`: Overheat Alert, `2`: Thermal Runaway) and returns mitigation actions. | JSON (or form data) with 6 numeric fields:<br>`{ "Temp_Sensor_1": float, "Temp_Sensor_2": float, "Temp_Sensor_3": float, "Ambient_Temp": float, "Charge_Rate": float, "Discharge_Rate": float }` | **200 OK:**<br>`{ "prediction": int, "condition": str, "confidence": float, "alternatives": [{"label": int, "condition": str, "probability": float}], "recommendation": {"status": str, "title": str, "summary": str, "actions": [{"feature": str, "current": float, "target": float, "reduce_by": float, "unit": str, "importance": float, "action": str}]} }`<br><br>**400 Bad Request:**<br>`{ "error": str }` (missing, non-numeric, or out-of-range input) |

---

## 8. Future Enhancements

- **Live IoT / Hardware Streaming:** Integrate MQTT or WebSockets to ingest real-time telemetry directly from embedded Battery Management Systems (BMS) and consumer devices.
- **Time-Series & RUL Forecasting:** Incorporate sequential models (e.g., LSTM, GRU, or Temporal Convolutional Networks) using `Timestamp` and `Plane_ID` history to estimate Remaining Useful Life (RUL) and forecast faults minutes or hours ahead.
- **Model Persistence & Online Retraining:** Save trained models (`joblib` / `onnx`) instead of retraining on startup, and support automated retraining pipelines as new field telemetry arrives.
- **Automated Edge Alerts & Closed-Loop Control:** Trigger push notifications, email/SMS alerts, or automated charge-rate throttling when an Overheat Alert or Thermal Runaway risk is detected.
- **Model Comparison & Explainability:** Benchmark Gradient Boosting (XGBoost/LightGBM) alongside Random Forest and add per-prediction SHAP explanations for deeper fault root-cause analysis.
