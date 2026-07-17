import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


st.set_page_config(
    page_title="Claude9 Cluster Monitor",
    page_icon="📊",
    layout="wide",
)

st.title("Claude9 Cluster Intelligence System")
st.write(
    "Practice dashboard for simulated cluster monitoring, "
    "workload prediction, anomaly detection, and scaling decisions."
)


@st.cache_resource
def train_workload_model():
    """Train XGBoost once on synthetic time-series cluster data."""
    rng = np.random.default_rng(42)
    rows = []
    active_users = 500
    request_history = []

    for step in range(1600):
        user_change = int(rng.integers(-25, 70))

        # Add occasional expected surges to the training data.
        if step % 300 == 240:
            user_change += int(rng.integers(1800, 4200))

        active_users = max(active_users + user_change, 50)

        request_rate = int(active_users * rng.uniform(1.5, 2.5))
        cpu_usage = min(
            100.0,
            20 + active_users * 0.008 + rng.uniform(-4, 4),
        )
        memory_usage = min(
            100.0,
            30 + active_users * 0.005 + rng.uniform(-3, 3),
        )
        response_time = max(
            0.1,
            0.3 + active_users * 0.0004 + rng.uniform(-0.1, 0.1),
        )

        previous_request_rate = (
            request_history[-1] if request_history else request_rate
        )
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
    training_frame["Next Request Rate"] = (
        training_frame["Request Rate"].shift(-1)
    )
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
    model.fit(
        training_frame[feature_columns],
        training_frame["Next Request Rate"],
    )

    return model, feature_columns


workload_model, workload_features = train_workload_model()


# --------------------------------------------------
# Session state initialization
# --------------------------------------------------
if "active_users" not in st.session_state:
    st.session_state.active_users = 500

if "history" not in st.session_state:
    st.session_state.history = []

if "inject_anomaly" not in st.session_state:
    st.session_state.inject_anomaly = False

if "current_event" not in st.session_state:
    st.session_state.current_event = "Normal Traffic"

if "cluster_nodes" not in st.session_state:
    st.session_state.cluster_nodes = [
        {"name": "Node 1", "capacity": 4000, "assigned_requests": 0.0, "cpu": 0.0, "memory": 0.0, "status": "Healthy"},
        {"name": "Node 2", "capacity": 4000, "assigned_requests": 0.0, "cpu": 0.0, "memory": 0.0, "status": "Healthy"},
        {"name": "Node 3", "capacity": 4000, "assigned_requests": 0.0, "cpu": 0.0, "memory": 0.0, "status": "Healthy"},
    ]

if "low_demand_count" not in st.session_state:
    st.session_state.low_demand_count = 0

if "system_logs" not in st.session_state:
    st.session_state.system_logs = []


def add_system_log(message):
    entry = f"{datetime.now().strftime('%H:%M:%S')} — {message}"
    if not st.session_state.system_logs or st.session_state.system_logs[-1] != entry:
        st.session_state.system_logs.append(entry)
    st.session_state.system_logs = st.session_state.system_logs[-50:]


def classify_node_status(cpu, memory):
    if cpu >= 90 or memory >= 90:
        return "Overloaded"
    if cpu >= 70 or memory >= 70:
        return "Moderate"
    return "Healthy"


def distribute_workload(nodes, total_requests):
    distributed = [dict(node) for node in nodes]
    if not distributed:
        return [], 0.0, 0.0

    scores = []
    for node in distributed:
        score = (max(5.0, 100.0 - float(node.get("cpu", 0))) * 0.6
                 + max(5.0, 100.0 - float(node.get("memory", 0))) * 0.4)
        scores.append(score)

    total_score = sum(scores) or len(distributed)
    for node, score in zip(distributed, scores):
        share = score / total_score
        assigned = total_requests * share
        utilization = assigned / max(float(node["capacity"]), 1.0)
        node["assigned_requests"] = round(assigned, 2)
        node["cpu"] = round(min(100.0, 18 + utilization * 82), 2)
        node["memory"] = round(min(100.0, 28 + utilization * 68), 2)
        node["status"] = classify_node_status(node["cpu"], node["memory"])

    avg_cpu = float(np.mean([n["cpu"] for n in distributed]))
    avg_memory = float(np.mean([n["memory"] for n in distributed]))
    return distributed, avg_cpu, avg_memory


# --------------------------------------------------
# Control buttons
# --------------------------------------------------
button_col1, button_col2, button_col3 = st.columns(3)

with button_col1:
    if st.button(
        "📈 Simulate Result-Day Spike",
        use_container_width=True,
    ):
        st.session_state.active_users += 5000
        st.session_state.current_event = "Result-Day Spike"
        add_system_log("Expected result-day traffic surge triggered.")

with button_col2:
    if st.button(
        "⚠️ Simulate System Anomaly",
        use_container_width=True,
    ):
        st.session_state.inject_anomaly = True
        st.session_state.current_event = "System Anomaly"
        add_system_log("Unexpected system anomaly simulation triggered.")

with button_col3:
    if st.button(
        "🔄 Reset Simulation",
        use_container_width=True,
    ):
        st.session_state.active_users = 500
        st.session_state.history = []
        st.session_state.inject_anomaly = False
        st.session_state.current_event = "Normal Traffic"
        st.session_state.low_demand_count = 0
        st.session_state.system_logs = []
        st.session_state.cluster_nodes = [
            {"name": f"Node {i}", "capacity": 4000, "assigned_requests": 0.0, "cpu": 0.0, "memory": 0.0, "status": "Healthy"}
            for i in range(1, 4)
        ]
        st.rerun()


# --------------------------------------------------
# Simulate normal cluster activity
# --------------------------------------------------
st.session_state.active_users += random.randint(-20, 60)
st.session_state.active_users = max(st.session_state.active_users, 50)
active_users = st.session_state.active_users

expected_request_rate = active_users * 2.0
expected_cpu_usage = 20 + active_users * 0.008
expected_memory_usage = 30 + active_users * 0.005
expected_response_time = 0.3 + active_users * 0.0004

request_rate = int(active_users * random.uniform(1.5, 2.5))
cpu_usage = min(
    100,
    expected_cpu_usage + random.uniform(-4, 4),
)
memory_usage = min(
    100,
    expected_memory_usage + random.uniform(-3, 3),
)
response_time = max(
    0.1,
    expected_response_time + random.uniform(-0.1, 0.1),
)


# --------------------------------------------------
# Inject a system anomaly
# --------------------------------------------------
if st.session_state.inject_anomaly:
    cpu_usage = min(100, cpu_usage + random.uniform(30, 45))
    memory_usage = min(100, memory_usage + random.uniform(20, 35))
    response_time += random.uniform(2.0, 4.0)
    st.session_state.inject_anomaly = False


# --------------------------------------------------
# Residual features for anomaly detection
# --------------------------------------------------
request_residual = request_rate - expected_request_rate
cpu_residual = cpu_usage - expected_cpu_usage
memory_residual = memory_usage - expected_memory_usage
response_residual = response_time - expected_response_time

previous_data = pd.DataFrame(st.session_state.history)

previous_request_rate = (
    int(previous_data["Request Rate"].iloc[-1])
    if not previous_data.empty
    else request_rate
)

if not previous_data.empty:
    recent_request_rates = (
        previous_data["Request Rate"].tail(4).tolist()
        + [request_rate]
    )
else:
    recent_request_rates = [request_rate]

rolling_request_mean = float(np.mean(recent_request_rates))
request_trend = request_rate - previous_request_rate


# --------------------------------------------------
# XGBoost Workload Prediction Engine
# --------------------------------------------------
prediction_input = pd.DataFrame(
    [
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
    ]
)

predicted_request_rate = int(
    max(
        workload_model.predict(
            prediction_input[workload_features]
        )[0],
        0,
    )
)

prediction_delta = predicted_request_rate - request_rate

if prediction_delta > 0:
    prediction_direction = "Increasing"
elif prediction_delta < 0:
    prediction_direction = "Decreasing"
else:
    prediction_direction = "Stable"


# --------------------------------------------------
# Prepare current reading
# --------------------------------------------------
current_reading = {
    "Time": datetime.now().strftime("%H:%M:%S"),
    "Active Users": active_users,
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
    "Event": st.session_state.current_event,
}


# --------------------------------------------------
# Anomaly Detection Module
# --------------------------------------------------
anomaly_status = "Collecting Data"
anomaly_detected = False

if len(previous_data) >= 20:
    anomaly_features = [
        "Request Residual",
        "CPU Residual",
        "Memory Residual",
        "Response Residual",
    ]

    training_data = previous_data[anomaly_features].tail(50)
    latest_data = pd.DataFrame([current_reading])[anomaly_features]

    anomaly_model = make_pipeline(
        StandardScaler(),
        IsolationForest(
            contamination=0.05,
            random_state=42,
        ),
    )
    anomaly_model.fit(training_data)
    latest_prediction = anomaly_model.predict(latest_data)[0]

    if latest_prediction == -1:
        anomaly_detected = True
        anomaly_status = "Anomaly Detected"
    else:
        anomaly_status = "Normal"

if st.session_state.current_event == "Result-Day Spike":
    anomaly_detected = False
    anomaly_status = "Expected Traffic Surge"


# --------------------------------------------------
# AI Decision Engine
# --------------------------------------------------
risk_score = 0
decision_reasons = []

if cpu_usage >= 85:
    risk_score += 30
elif cpu_usage >= 70:
    risk_score += 18

if memory_usage >= 85:
    risk_score += 20
elif memory_usage >= 70:
    risk_score += 12

if response_time >= 3:
    risk_score += 20
elif response_time >= 1.5:
    risk_score += 12

if request_rate >= 10000:
    risk_score += 10
elif request_rate >= 6000:
    risk_score += 6

if predicted_request_rate >= 12000:
    risk_score += 20
elif predicted_request_rate >= 7000:
    risk_score += 12
elif prediction_delta >= 2500:
    risk_score += 8
elif prediction_delta >= 1000:
    risk_score += 4

if anomaly_detected:
    risk_score += 20

risk_score = min(risk_score, 100)

if risk_score >= 70:
    risk_level = "HIGH"
    recommendation = "Scale Up"
    alert_message = (
        "High overload risk detected. "
        "Additional resources are recommended."
    )
elif risk_score >= 40:
    risk_level = "MEDIUM"
    recommendation = "Prepare Additional Resources"
    alert_message = (
        "System demand is increasing. "
        "Prepare capacity and monitor the cluster closely."
    )
else:
    risk_level = "LOW"
    recommendation = "Maintain Capacity"
    alert_message = "System is operating normally."

if anomaly_detected:
    recommendation = "Investigate System Anomaly"
    alert_message = (
        "Unexpected resource behavior detected. "
        "Investigate the affected resources before scaling."
    )

if not decision_reasons:
    decision_reasons.append("All monitored values are within normal limits.")


# --------------------------------------------------
# Cluster workload distribution and autoscaling
# --------------------------------------------------
pre_nodes, before_avg_cpu, before_avg_memory = distribute_workload(
    st.session_state.cluster_nodes, predicted_request_rate
)
before_capacity = sum(node["capacity"] for node in pre_nodes)
scale_action = "No scaling action"
scale_explanation = "Current capacity is sufficient."

needs_scale_up = (
    not anomaly_detected
    and (
        predicted_request_rate > before_capacity * 0.85
        or before_avg_cpu >= 80
        or risk_level == "HIGH"
    )
)

if needs_scale_up:
    node_name = f"Node {len(st.session_state.cluster_nodes) + 1}"
    st.session_state.cluster_nodes.append(
        {"name": node_name, "capacity": 4000, "assigned_requests": 0.0, "cpu": 0.0, "memory": 0.0, "status": "Healthy"}
    )
    st.session_state.low_demand_count = 0
    scale_action = f"Scale Up: Added {node_name}"
    scale_explanation = "Predicted demand or utilization exceeded the safe threshold."
    add_system_log(f"{node_name} added and workload redistributed.")
elif (
    risk_level == "LOW"
    and predicted_request_rate < before_capacity * 0.35
    and len(st.session_state.cluster_nodes) > 2
):
    st.session_state.low_demand_count += 1
    if st.session_state.low_demand_count >= 5:
        removed = min(st.session_state.cluster_nodes, key=lambda n: n.get("assigned_requests", 0))
        st.session_state.cluster_nodes = [n for n in st.session_state.cluster_nodes if n["name"] != removed["name"]]
        st.session_state.low_demand_count = 0
        scale_action = f"Scale Down: Removed {removed['name']}"
        scale_explanation = "Demand stayed low for five consecutive readings."
        add_system_log(f"{removed['name']} removed after sustained low demand.")
    else:
        scale_action = "Monitoring for Scale Down"
        scale_explanation = f"Low-demand reading {st.session_state.low_demand_count}/5."
else:
    st.session_state.low_demand_count = 0

post_nodes, after_avg_cpu, after_avg_memory = distribute_workload(
    st.session_state.cluster_nodes, predicted_request_rate
)
st.session_state.cluster_nodes = post_nodes
after_capacity = sum(node["capacity"] for node in post_nodes)

if anomaly_detected:
    scale_action = "Autoscaling Paused"
    scale_explanation = "Anomaly investigation is prioritized before changing capacity."
    add_system_log("Autoscaling paused because an anomaly was detected.")

# --------------------------------------------------
# Save current reading
# --------------------------------------------------
current_reading["Risk Score"] = risk_score
current_reading["Risk Level"] = risk_level
current_reading["Recommendation"] = recommendation
current_reading["Anomaly"] = 1 if anomaly_detected else 0
current_reading["Active Nodes"] = len(post_nodes)
current_reading["Cluster Capacity"] = after_capacity
current_reading["Average Node CPU"] = round(after_avg_cpu, 2)
current_reading["Scaling Action"] = scale_action

st.session_state.history.append(current_reading)
st.session_state.history = st.session_state.history[-120:]
data = pd.DataFrame(st.session_state.history)


# --------------------------------------------------
# Dashboard metric cards
# --------------------------------------------------
row1_col1, row1_col2, row1_col3, row1_col4 = st.columns(4)

row1_col1.metric("Active Users", f"{active_users:,}")
row1_col2.metric("Current Request Rate", f"{request_rate:,}/min")
row1_col3.metric(
    "Predicted Request Rate",
    f"{predicted_request_rate:,}/min",
    delta=f"{prediction_delta:+,}/min",
)
row1_col4.metric("Risk Score", f"{risk_score}%")

row2_col1, row2_col2, row2_col3, row2_col4 = st.columns(4)

row2_col1.metric("CPU Usage", f"{cpu_usage:.1f}%")
row2_col2.metric("Memory Usage", f"{memory_usage:.1f}%")
row2_col3.metric("Response Time", f"{response_time:.2f}s")
row2_col4.metric("Active Nodes", len(post_nodes))


# --------------------------------------------------
# Current event
# --------------------------------------------------
st.subheader("Current Simulation Event")

if st.session_state.current_event == "System Anomaly":
    st.error("System Anomaly Simulation")
elif st.session_state.current_event == "Result-Day Spike":
    st.warning("Expected Result-Day Traffic Surge")
else:
    st.info("Normal Traffic")


# --------------------------------------------------
# Workload prediction status
# --------------------------------------------------
st.subheader("XGBoost Workload Prediction")

prediction_col1, prediction_col2 = st.columns(2)
prediction_col1.info(
    f"Current request rate: {request_rate:,}/min"
)
prediction_col2.info(
    f"Predicted next request rate: {predicted_request_rate:,}/min"
)

if prediction_delta >= 1000:
    st.warning(
        "XGBoost predicts a significant increase "
        "in near-future demand."
    )
elif prediction_delta <= -1000:
    st.success(
        "XGBoost predicts that near-future demand will decrease."
    )
else:
    st.success(
        "XGBoost predicts relatively stable near-future demand."
    )


# --------------------------------------------------
# System status
# --------------------------------------------------
st.subheader("System Status")

if risk_level == "HIGH":
    st.error(f"Risk Level: {risk_level}")
elif risk_level == "MEDIUM":
    st.warning(f"Risk Level: {risk_level}")
else:
    st.success(f"Risk Level: {risk_level}")

st.info(f"Recommendation: {recommendation}")
st.write(alert_message)


# --------------------------------------------------
# Anomaly detection status
# --------------------------------------------------
st.subheader("Anomaly Detection")

if anomaly_status == "Anomaly Detected":
    st.error("⚠️ Unexpected system anomaly detected.")
elif anomaly_status == "Expected Traffic Surge":
    st.warning(
        "High traffic detected, but the metric relationships "
        "match an expected demand surge."
    )
elif anomaly_status == "Normal":
    st.success("System behavior is normal.")
else:
    remaining = max(20 - len(previous_data), 0)
    st.info(
        f"Collecting anomaly-detection baseline data. "
        f"{remaining} readings remaining."
    )


# --------------------------------------------------
# Decision explanation
# --------------------------------------------------
st.subheader("Why This Decision Was Made")
for reason in decision_reasons:
    st.write(f"• {reason}")

# --------------------------------------------------
# Cluster workload distribution and autoscaling
# --------------------------------------------------
st.subheader("Cluster Workload Distribution & Autoscaling")

auto_col1, auto_col2, auto_col3 = st.columns(3)
auto_col1.metric("Scaling Action", scale_action)
auto_col2.metric(
    "Cluster Capacity",
    f"{after_capacity:,.0f}/min",
    delta=f"{after_capacity - before_capacity:+,.0f}",
)
auto_col3.metric(
    "Average Node CPU",
    f"{after_avg_cpu:.1f}%",
    delta=f"{after_avg_cpu - before_avg_cpu:+.1f}%",
    delta_color="inverse",
)
st.write(scale_explanation)

comparison_data = pd.DataFrame({
    "State": ["Before Optimization", "After Optimization"],
    "Active Nodes": [len(pre_nodes), len(post_nodes)],
    "Total Capacity": [before_capacity, after_capacity],
    "Average CPU": [round(before_avg_cpu, 2), round(after_avg_cpu, 2)],
    "Average Memory": [round(before_avg_memory, 2), round(after_avg_memory, 2)],
})
st.dataframe(comparison_data, use_container_width=True, hide_index=True)

node_data = pd.DataFrame(post_nodes).rename(columns={
    "name": "Node",
    "capacity": "Capacity",
    "assigned_requests": "Assigned Requests",
    "cpu": "CPU Usage",
    "memory": "Memory Usage",
    "status": "Status",
})
st.dataframe(
    node_data[["Node", "Assigned Requests", "Capacity", "CPU Usage", "Memory Usage", "Status"]],
    use_container_width=True,
    hide_index=True,
)
st.bar_chart(node_data, x="Node", y="Assigned Requests")

# --------------------------------------------------
# Charts
# --------------------------------------------------
st.subheader("Current vs Predicted Request Rate")
st.line_chart(
    data,
    x="Time",
    y=["Request Rate", "Predicted Request Rate"],
)

st.subheader("Live Traffic Growth")
st.line_chart(
    data,
    x="Time",
    y=["Active Users", "Request Rate"],
)

st.subheader("Resource Usage")
st.line_chart(
    data,
    x="Time",
    y=["CPU Usage", "Memory Usage"],
)

st.subheader("Response Time")
st.line_chart(data, x="Time", y="Response Time")

st.subheader("Risk Score History")
st.line_chart(data, x="Time", y="Risk Score")


# --------------------------------------------------
# Recent readings
# --------------------------------------------------
st.subheader("Recent Cluster Readings")

visible_columns = [
    "Time",
    "Event",
    "Active Users",
    "Request Rate",
    "Predicted Request Rate",
    "Prediction Direction",
    "CPU Usage",
    "Memory Usage",
    "Response Time",
    "Risk Score",
    "Risk Level",
    "Active Nodes",
    "Scaling Action",
    "Recommendation",
    "Anomaly",
]

st.dataframe(
    data[visible_columns].tail(10),
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# System event log
# --------------------------------------------------
st.subheader("System Event Log")
if st.session_state.system_logs:
    for log_entry in reversed(st.session_state.system_logs[-10:]):
        st.write(log_entry)
else:
    st.info("No system actions recorded yet.")

# Return one-time event label to normal after recording it.
st.session_state.current_event = "Normal Traffic"


# --------------------------------------------------
# Refresh every second
# --------------------------------------------------
time.sleep(1)
st.rerun()
