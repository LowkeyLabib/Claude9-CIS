"""XGBoost workload forecasting, Isolation Forest detection, and risk decisions."""

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config import ANOMALY_BASELINE_READINGS, ANOMALY_TRAINING_WINDOW
from utils import display_time


@st.cache_resource
def train_workload_model() -> tuple[XGBRegressor, list[str]]:
    """Train XGBoost once on deterministic synthetic time-series data."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, float | int]] = []
    active_users = 500
    request_history: list[int] = []

    for step in range(1600):
        user_change = int(rng.integers(-25, 70))
        if step % 300 == 240:
            user_change += int(rng.integers(1800, 4200))

        active_users = max(active_users + user_change, 50)
        request_rate = int(active_users * rng.uniform(1.5, 2.5))
        cpu_usage = min(100.0, 20 + active_users * 0.008 + rng.uniform(-4, 4))
        memory_usage = min(
            100.0,
            30 + active_users * 0.005 + rng.uniform(-3, 3),
        )
        response_time = max(
            0.1,
            0.3 + active_users * 0.0004 + rng.uniform(-0.1, 0.1),
        )

        previous_request_rate = request_history[-1] if request_history else request_rate
        recent_values = request_history[-4:] + [request_rate]
        rolling_request_mean = float(np.mean(recent_values))
        request_trend = request_rate - previous_request_rate

        rows.append(
            {
                "Active Users": active_users,
                "Request Rate": request_rate,
                "CPU Usage": cpu_usage,
                "Memory Usage": memory_usage,
                "Response Time": response_time,
                "Previous Request Rate": previous_request_rate,
                "Rolling Request Mean": rolling_request_mean,
                "Request Trend": request_trend,
            }
        )
        request_history.append(request_rate)

    training_frame = pd.DataFrame(rows)
    training_frame["Next Request Rate"] = training_frame["Request Rate"].shift(-1)
    training_frame = training_frame.dropna()

    feature_columns = [
        "Active Users",
        "Request Rate",
        "CPU Usage",
        "Memory Usage",
        "Response Time",
        "Previous Request Rate",
        "Rolling Request Mean",
        "Request Trend",
    ]

    model = XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2,
    )
    model.fit(training_frame[feature_columns], training_frame["Next Request Rate"])
    return model, feature_columns


def predict_workload(
    metrics: dict[str, float | int],
    history: list[dict[str, Any]],
    current_event: str,
    model: XGBRegressor,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Predict the next request rate and create the current reading."""
    request_rate = int(metrics["request_rate"])
    cpu_usage = float(metrics["cpu_usage"])
    memory_usage = float(metrics["memory_usage"])
    response_time = float(metrics["response_time"])

    request_residual = request_rate - float(metrics["expected_request_rate"])
    cpu_residual = cpu_usage - float(metrics["expected_cpu_usage"])
    memory_residual = memory_usage - float(metrics["expected_memory_usage"])
    response_residual = response_time - float(metrics["expected_response_time"])

    previous_data = pd.DataFrame(history)
    previous_request_rate = (
        int(previous_data["Request Rate"].iloc[-1])
        if not previous_data.empty
        else request_rate
    )
    recent_request_rates = (
        previous_data["Request Rate"].tail(4).tolist() + [request_rate]
        if not previous_data.empty
        else [request_rate]
    )
    rolling_request_mean = float(np.mean(recent_request_rates))
    request_trend = request_rate - previous_request_rate

    prediction_input = pd.DataFrame(
        [
            {
                "Active Users": int(metrics["active_users"]),
                "Request Rate": request_rate,
                "CPU Usage": cpu_usage,
                "Memory Usage": memory_usage,
                "Response Time": response_time,
                "Previous Request Rate": previous_request_rate,
                "Rolling Request Mean": rolling_request_mean,
                "Request Trend": request_trend,
            }
        ]
    )

    predicted_request_rate = int(
        max(model.predict(prediction_input[feature_columns])[0], 0)
    )
    prediction_delta = predicted_request_rate - request_rate
    prediction_direction = (
        "Increasing"
        if prediction_delta > 0
        else "Decreasing"
        if prediction_delta < 0
        else "Stable"
    )

    current_reading = {
        "Time": display_time(),
        "Active Users": int(metrics["active_users"]),
        "Request Rate": request_rate,
        "Predicted Request Rate": predicted_request_rate,
        "Prediction Direction": prediction_direction,
        "CPU Usage": round(cpu_usage, 2),
        "Memory Usage": round(memory_usage, 2),
        "Response Time": round(response_time, 2),
        "Request Residual": round(request_residual, 2),
        "CPU Residual": round(cpu_residual, 2),
        "Memory Residual": round(memory_residual, 2),
        "Response Residual": round(response_residual, 2),
        "Event": current_event,
    }

    return {
        "previous_data": previous_data,
        "predicted_request_rate": predicted_request_rate,
        "prediction_delta": prediction_delta,
        "prediction_direction": prediction_direction,
        "current_reading": current_reading,
    }


def detect_anomaly(
    previous_data: pd.DataFrame,
    current_reading: dict[str, Any],
    current_event: str,
) -> dict[str, Any]:
    """Detect abnormal residual relationships with Isolation Forest."""
    anomaly_status = "Collecting Data"
    anomaly_detected = False

    if len(previous_data) >= ANOMALY_BASELINE_READINGS:
        anomaly_features = [
            "Request Residual",
            "CPU Residual",
            "Memory Residual",
            "Response Residual",
        ]
        training_data = previous_data[anomaly_features].tail(
            ANOMALY_TRAINING_WINDOW
        )
        latest_data = pd.DataFrame([current_reading])[anomaly_features]

        anomaly_model = make_pipeline(
            StandardScaler(),
            IsolationForest(contamination=0.05, random_state=42),
        )
        anomaly_model.fit(training_data)
        anomaly_detected = anomaly_model.predict(latest_data)[0] == -1
        anomaly_status = "Anomaly Detected" if anomaly_detected else "Normal"

    if current_event == "Result-Day Spike":
        anomaly_detected = False
        anomaly_status = "Expected Traffic Surge"

    return {
        "anomaly_detected": anomaly_detected,
        "anomaly_status": anomaly_status,
    }


def evaluate_risk(
    metrics: dict[str, float | int],
    predicted_request_rate: int,
    prediction_delta: int,
    anomaly_detected: bool,
) -> dict[str, Any]:
    """Calculate risk, recommendation, alert, and human-readable reasons."""
    cpu_usage = float(metrics["cpu_usage"])
    memory_usage = float(metrics["memory_usage"])
    response_time = float(metrics["response_time"])
    request_rate = int(metrics["request_rate"])

    risk_score = 0
    decision_reasons: list[str] = []

    if cpu_usage >= 85:
        risk_score += 30
        decision_reasons.append("CPU usage is above 85%.")
    elif cpu_usage >= 70:
        risk_score += 18
        decision_reasons.append("CPU usage is above 70%.")

    if memory_usage >= 85:
        risk_score += 20
        decision_reasons.append("Memory usage is above 85%.")
    elif memory_usage >= 70:
        risk_score += 12
        decision_reasons.append("Memory usage is above 70%.")

    if response_time >= 3:
        risk_score += 20
        decision_reasons.append("Response time is above 3 seconds.")
    elif response_time >= 1.5:
        risk_score += 12
        decision_reasons.append("Response time is above 1.5 seconds.")

    if request_rate >= 10000:
        risk_score += 10
        decision_reasons.append("Current request volume is extremely high.")
    elif request_rate >= 6000:
        risk_score += 6
        decision_reasons.append("Current request volume is elevated.")

    if predicted_request_rate >= 12000:
        risk_score += 20
        decision_reasons.append(
            "XGBoost predicts more than 12,000 requests/min."
        )
    elif predicted_request_rate >= 7000:
        risk_score += 12
        decision_reasons.append("XGBoost predicts more than 7,000 requests/min.")
    elif prediction_delta >= 2500:
        risk_score += 8
        decision_reasons.append(
            "Predicted demand rises by at least 2,500 requests/min."
        )
    elif prediction_delta >= 1000:
        risk_score += 4
        decision_reasons.append(
            "Predicted demand rises by at least 1,000 requests/min."
        )

    if anomaly_detected:
        risk_score += 20
        decision_reasons.append("Isolation Forest detected abnormal behavior.")

    risk_score = min(risk_score, 100)
    if risk_score >= 70:
        risk_level = "HIGH"
        recommendation = "Scale Up"
        alert_message = (
            "High overload risk detected. Additional resources are recommended."
        )
    elif risk_score >= 40:
        risk_level = "MEDIUM"
        recommendation = "Prepare Additional Resources"
        alert_message = (
            "Demand is increasing. Prepare capacity and monitor the cluster closely."
        )
    else:
        risk_level = "LOW"
        recommendation = "Maintain Capacity"
        alert_message = "System is operating normally."

    if anomaly_detected:
        recommendation = "Investigate System Anomaly"
        alert_message = (
            "Automatic scaling is suspended until the anomaly is investigated."
        )

    if not decision_reasons:
        decision_reasons.append("All monitored values are within normal limits.")

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "alert_message": alert_message,
        "decision_reasons": decision_reasons,
    }
