"""Claude9 Cluster Intelligence System — Streamlit application entry point."""

import time

import pandas as pd
import streamlit as st

from config import (
    APP_CAPTION,
    APP_TITLE,
    AUTO_REFRESH_ENABLED,
    PAGE_CONFIG,
    REFRESH_SECONDS,
)

# Streamlit requires page configuration before other Streamlit commands,
# including cached model decorators imported from application modules.
st.set_page_config(**PAGE_CONFIG)

from cluster import apply_pending_node_failure, refresh_heartbeats  # noqa: E402
from dashboard import (  # noqa: E402
    render_dashboard,
    render_sidebar,
    render_simulation_controls,
)
from forecast_scorecard_guard import (  # noqa: E402
    evaluate_forecast_trust,
    get_forecast_guard_summary,
    score_pending_forecast,
    store_pending_forecast,
)
from models import (  # noqa: E402
    detect_anomaly,
    evaluate_risk,
    predict_workload,
    train_workload_model,
)
from simulator import simulate_workload  # noqa: E402
from state import (  # noqa: E402
    append_history,
    initialize_session_state,
    run_guarded_autoscaling,
)

initialize_session_state()

st.title(APP_TITLE)
st.caption(APP_CAPTION)

render_sidebar(st.session_state)
render_simulation_controls(st.session_state)

workload_model, workload_features = train_workload_model()
metrics = simulate_workload(st.session_state)

# Score forecast N-1 against the newly arrived real request-rate reading.
# This happens before forecast N is created, preventing same-reading scoring.
score_pending_forecast(st.session_state, float(metrics["request_rate"]))
evaluate_forecast_trust(st.session_state)

apply_pending_node_failure(st.session_state)
st.session_state["cluster_nodes"] = refresh_heartbeats(
    st.session_state["cluster_nodes"]
)

prediction = predict_workload(
    metrics,
    st.session_state["history"],
    st.session_state["current_event"],
    workload_model,
    workload_features,
)

# Forecast N is now stored specifically for the next real reading.
store_pending_forecast(
    st.session_state,
    prediction["predicted_request_rate"],
)

anomaly = detect_anomaly(
    prediction["previous_data"],
    prediction["current_reading"],
    st.session_state["current_event"],
)
risk = evaluate_risk(
    metrics,
    prediction["predicted_request_rate"],
    prediction["prediction_delta"],
    anomaly["anomaly_detected"],
)
scaling = run_guarded_autoscaling(
    st.session_state,
    prediction["predicted_request_rate"],
    risk["risk_level"],
    anomaly["anomaly_detected"],
    current_request_rate=float(metrics["request_rate"]),
    cpu_usage=float(metrics["cpu_usage"]),
    memory_usage=float(metrics["memory_usage"]),
    response_time=float(metrics["response_time"]),
)

forecast_summary = get_forecast_guard_summary(st.session_state)

current_reading = prediction["current_reading"]
current_reading.update(
    {
        "Risk Score": risk["risk_score"],
        "Risk Level": risk["risk_level"],
        "Recommendation": risk["recommendation"],
        "Anomaly": 1 if anomaly["anomaly_detected"] else 0,
        "Active Nodes": len(scaling["active_post_nodes"]),
        "Offline Nodes": len(scaling["post_nodes"])
        - len(scaling["active_post_nodes"]),
        "Cluster Capacity": scaling["after_capacity"],
        "Average Node CPU": round(scaling["after_avg_cpu"], 2),
        "Scaling Action": scaling["scale_action"],
        "Transaction Status": scaling["transaction_status"],
        "Forecast Trust": forecast_summary["trust_status"],
        "AI Autonomy": forecast_summary["autonomy_level"],
        "Predictive Ops": (
            "ON" if forecast_summary["predictive_ops_enabled"] else "ADVISORY"
        ),
        "Forecast Accuracy": forecast_summary["rolling_accuracy"],
        "Action Reason": scaling["action_reason"],
    }
)
append_history(st.session_state, current_reading)
data = pd.DataFrame(st.session_state["history"])

render_dashboard(
    st.session_state,
    metrics,
    prediction,
    anomaly,
    risk,
    scaling,
    data,
)

st.session_state["current_event"] = "Normal Traffic"
if AUTO_REFRESH_ENABLED:
    time.sleep(REFRESH_SECONDS)
    st.rerun()
