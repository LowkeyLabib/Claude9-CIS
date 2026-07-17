import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


# ==================================================
# Application and safety configuration
# ==================================================
st.set_page_config(
    page_title="Claude9 Cluster Monitor",
    page_icon="🛡️",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
RECOVERY_FILE = APP_DIR / "recovery_state.json"

SAFETY_CONFIG = {
    "min_nodes": 2,
    "max_nodes": 8,
    "node_capacity": 4000,
    "scale_up_cooldown_seconds": 10,
    "scale_down_cooldown_seconds": 20,
    "rollback_failure_threshold": 3,
    "heartbeat_timeout_seconds": 8,
    "max_snapshot_history": 8,
    "max_log_entries": 100,
    "low_demand_readings_for_scale_down": 5,
}

st.title("Claude9 Cluster Intelligence System")
st.caption(
    "AI-assisted workload prediction, anomaly detection, guarded autoscaling, "
    "fault recovery, transactional rollback, and persistent recovery state."
)


# ==================================================
# Model training
# ==================================================
@st.cache_resource
def train_workload_model():
    """Train XGBoost once on synthetic time-series cluster data."""
    rng = np.random.default_rng(42)
    rows = []
    active_users = 500
    request_history = []

    for step in range(1600):
        user_change = int(rng.integers(-25, 70))
        if step % 300 == 240:
            user_change += int(rng.integers(1800, 4200))

        active_users = max(active_users + user_change, 50)
        request_rate = int(active_users * rng.uniform(1.5, 2.5))
        cpu_usage = min(100.0, 20 + active_users * 0.008 + rng.uniform(-4, 4))
        memory_usage = min(100.0, 30 + active_users * 0.005 + rng.uniform(-3, 3))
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


workload_model, workload_features = train_workload_model()


# ==================================================
# State helpers
# ==================================================
def utc_timestamp():
    return time.time()


def display_time(timestamp=None):
    value = timestamp if timestamp is not None else utc_timestamp()
    return datetime.fromtimestamp(value).strftime("%H:%M:%S")


def make_node(index, status="Healthy"):
    now = utc_timestamp()
    return {
        "name": f"Node {index}",
        "capacity": SAFETY_CONFIG["node_capacity"],
        "assigned_requests": 0.0,
        "cpu": 0.0,
        "memory": 0.0,
        "status": status,
        "last_heartbeat": now,
        "health_score": 100.0,
    }


def default_cluster_nodes():
    return [make_node(index) for index in range(1, 4)]


def default_recovery_payload():
    return {
        "version": 1,
        "saved_at": utc_timestamp(),
        "cluster_nodes": default_cluster_nodes(),
        "last_committed_nodes": default_cluster_nodes(),
        "snapshots": [],
        "system_logs": [],
        "last_scale_time": 0.0,
        "low_demand_count": 0,
    }


def sanitize_node(node):
    safe = make_node(1)
    safe.update({key: node.get(key, safe[key]) for key in safe})
    safe["name"] = str(safe["name"])
    safe["capacity"] = int(max(1, safe["capacity"]))
    safe["assigned_requests"] = float(max(0.0, safe["assigned_requests"]))
    safe["cpu"] = float(np.clip(safe["cpu"], 0, 100))
    safe["memory"] = float(np.clip(safe["memory"], 0, 100))
    safe["last_heartbeat"] = float(safe["last_heartbeat"])
    safe["health_score"] = float(np.clip(safe["health_score"], 0, 100))
    safe["status"] = str(safe["status"])
    return safe


def load_recovery_state():
    if not RECOVERY_FILE.exists():
        return default_recovery_payload(), None

    try:
        payload = json.loads(RECOVERY_FILE.read_text(encoding="utf-8"))
        nodes = [sanitize_node(node) for node in payload.get("cluster_nodes", [])]
        committed = [
            sanitize_node(node)
            for node in payload.get("last_committed_nodes", nodes)
        ]

        if not (SAFETY_CONFIG["min_nodes"] <= len(nodes) <= SAFETY_CONFIG["max_nodes"]):
            raise ValueError("Recovered node count violates safety limits.")

        payload["cluster_nodes"] = nodes
        payload["last_committed_nodes"] = committed or copy.deepcopy(nodes)
        payload["snapshots"] = payload.get("snapshots", [])[-SAFETY_CONFIG["max_snapshot_history"] :]
        payload["system_logs"] = payload.get("system_logs", [])[-SAFETY_CONFIG["max_log_entries"] :]
        payload["last_scale_time"] = float(payload.get("last_scale_time", 0.0))
        payload["low_demand_count"] = int(payload.get("low_demand_count", 0))
        return payload, "Recovery state restored from disk."
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return default_recovery_payload(), f"Recovery file was invalid and safely ignored: {exc}"


def persist_recovery_state():
    payload = {
        "version": 1,
        "saved_at": utc_timestamp(),
        "cluster_nodes": st.session_state.cluster_nodes,
        "last_committed_nodes": st.session_state.last_committed_nodes,
        "snapshots": st.session_state.cluster_snapshots[-SAFETY_CONFIG["max_snapshot_history"] :],
        "system_logs": st.session_state.system_logs[-SAFETY_CONFIG["max_log_entries"] :],
        "last_scale_time": st.session_state.last_scale_time,
        "low_demand_count": st.session_state.low_demand_count,
    }

    temporary = RECOVERY_FILE.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(RECOVERY_FILE)
        st.session_state.persistence_error = ""
    except OSError as exc:
        st.session_state.persistence_error = str(exc)


def add_system_log(message, initiator="System", result="Info"):
    entry = {
        "time": display_time(),
        "timestamp": utc_timestamp(),
        "initiator": initiator,
        "result": result,
        "message": message,
    }
    st.session_state.system_logs.append(entry)
    st.session_state.system_logs = st.session_state.system_logs[-SAFETY_CONFIG["max_log_entries"] :]


def initialize_session_state():
    recovered, recovery_message = load_recovery_state()

    defaults = {
        "active_users": 500,
        "history": [],
        "inject_anomaly": False,
        "simulate_node_failure": False,
        "current_event": "Normal Traffic",
        "cluster_nodes": recovered["cluster_nodes"],
        "last_committed_nodes": recovered["last_committed_nodes"],
        "cluster_snapshots": recovered["snapshots"],
        "low_demand_count": recovered["low_demand_count"],
        "system_logs": recovered["system_logs"],
        "last_scale_time": recovered["last_scale_time"],
        "consecutive_validation_failures": 0,
        "pending_transaction": None,
        "persistence_error": "",
        "recovery_notice": recovery_message,
        "autoscaling_enabled": True,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ==================================================
# Cluster safety and reliability helpers
# ==================================================
def classify_node_status(cpu, memory, heartbeat_age):
    if heartbeat_age > SAFETY_CONFIG["heartbeat_timeout_seconds"]:
        return "Offline"
    if cpu >= 90 or memory >= 90:
        return "Overloaded"
    if cpu >= 70 or memory >= 70:
        return "Moderate"
    return "Healthy"


def calculate_health_score(cpu, memory, status):
    if status == "Offline":
        return 0.0
    score = 100.0 - (cpu * 0.55 + memory * 0.35)
    if status == "Overloaded":
        score -= 10
    return round(float(np.clip(score, 0, 100)), 2)


def refresh_heartbeats(nodes):
    now = utc_timestamp()
    refreshed = []

    for node in nodes:
        current = dict(node)
        if current.get("status") != "Offline":
            current["last_heartbeat"] = now
        refreshed.append(current)
    return refreshed


def distribute_workload(nodes, total_requests):
    distributed = [sanitize_node(node) for node in nodes]
    if not distributed:
        return [], 0.0, 0.0

    now = utc_timestamp()
    active_nodes = []
    for node in distributed:
        heartbeat_age = now - float(node.get("last_heartbeat", now))
        if node.get("status") == "Offline" or heartbeat_age > SAFETY_CONFIG["heartbeat_timeout_seconds"]:
            node["status"] = "Offline"
            node["assigned_requests"] = 0.0
            node["cpu"] = 0.0
            node["memory"] = 0.0
            node["health_score"] = 0.0
        else:
            active_nodes.append(node)

    if not active_nodes:
        return distributed, 0.0, 0.0

    scores = []
    for node in active_nodes:
        score = (
            max(5.0, 100.0 - float(node.get("cpu", 0))) * 0.6
            + max(5.0, 100.0 - float(node.get("memory", 0))) * 0.4
        )
        scores.append(score)

    total_score = sum(scores) or len(active_nodes)
    for node, score in zip(active_nodes, scores):
        assigned = total_requests * (score / total_score)
        utilization = assigned / max(float(node["capacity"]), 1.0)
        node["assigned_requests"] = round(assigned, 2)
        node["cpu"] = round(min(100.0, 18 + utilization * 82), 2)
        node["memory"] = round(min(100.0, 28 + utilization * 68), 2)
        heartbeat_age = now - float(node["last_heartbeat"])
        node["status"] = classify_node_status(node["cpu"], node["memory"], heartbeat_age)
        node["health_score"] = calculate_health_score(node["cpu"], node["memory"], node["status"])

    healthy_or_loaded = [node for node in distributed if node["status"] != "Offline"]
    avg_cpu = float(np.mean([node["cpu"] for node in healthy_or_loaded])) if healthy_or_loaded else 0.0
    avg_memory = float(np.mean([node["memory"] for node in healthy_or_loaded])) if healthy_or_loaded else 0.0
    return distributed, avg_cpu, avg_memory


def create_snapshot(reason, action):
    snapshot = {
        "id": f"snapshot-{int(utc_timestamp() * 1000)}",
        "timestamp": utc_timestamp(),
        "time": display_time(),
        "reason": reason,
        "action": action,
        "nodes": copy.deepcopy(st.session_state.cluster_nodes),
        "last_scale_time": st.session_state.last_scale_time,
        "low_demand_count": st.session_state.low_demand_count,
    }
    st.session_state.cluster_snapshots.append(snapshot)
    st.session_state.cluster_snapshots = st.session_state.cluster_snapshots[-SAFETY_CONFIG["max_snapshot_history"] :]
    return snapshot


def restore_snapshot(snapshot, initiator="System", reason="Rollback requested"):
    try:
        restored_nodes = [sanitize_node(node) for node in snapshot["nodes"]]
        if not (SAFETY_CONFIG["min_nodes"] <= len(restored_nodes) <= SAFETY_CONFIG["max_nodes"]):
            raise ValueError("Snapshot violates node-count safety limits.")

        st.session_state.cluster_nodes = restored_nodes
        st.session_state.last_committed_nodes = copy.deepcopy(restored_nodes)
        st.session_state.last_scale_time = float(snapshot.get("last_scale_time", 0.0))
        st.session_state.low_demand_count = int(snapshot.get("low_demand_count", 0))
        st.session_state.pending_transaction = None
        st.session_state.consecutive_validation_failures = 0
        add_system_log(reason, initiator=initiator, result="Rollback")
        persist_recovery_state()
        return True, "Previous committed cluster state restored."
    except (KeyError, TypeError, ValueError) as exc:
        add_system_log(f"Rollback failed: {exc}", initiator=initiator, result="Failed")
        return False, str(exc)


def validate_cluster(nodes, predicted_request_rate):
    if not nodes:
        return False, ["No cluster nodes are available."]

    reasons = []
    active_nodes = [node for node in nodes if node["status"] != "Offline"]
    if len(active_nodes) < SAFETY_CONFIG["min_nodes"]:
        reasons.append("Healthy node count is below the configured minimum.")

    if len(nodes) > SAFETY_CONFIG["max_nodes"]:
        reasons.append("Node count exceeds the configured maximum.")

    capacity = sum(node["capacity"] for node in active_nodes)
    if capacity < predicted_request_rate:
        reasons.append("Healthy cluster capacity is below predicted demand.")

    if any(node["cpu"] >= 98 or node["memory"] >= 98 for node in active_nodes):
        reasons.append("At least one node remains critically overloaded.")

    if not active_nodes:
        reasons.append("No healthy nodes remain after the operation.")

    return not reasons, reasons


def cooldown_remaining():
    elapsed = utc_timestamp() - st.session_state.last_scale_time
    return max(0, SAFETY_CONFIG["scale_up_cooldown_seconds"] - elapsed)


def run_scaling_transaction(action, reason, predicted_request_rate):
    """Snapshot -> apply -> validate -> commit/rollback."""
    snapshot = create_snapshot(reason, action)
    st.session_state.pending_transaction = {
        "action": action,
        "reason": reason,
        "snapshot_id": snapshot["id"],
        "status": "Started",
    }
    add_system_log(f"Scaling transaction started: {action}. Snapshot created.", result="Started")

    nodes = copy.deepcopy(st.session_state.cluster_nodes)

    if action == "scale_up":
        if len(nodes) >= SAFETY_CONFIG["max_nodes"]:
            return False, "Maximum node limit reached."
        next_index = max(
            [int(node["name"].split()[-1]) for node in nodes if node["name"].split()[-1].isdigit()]
            or [len(nodes)]
        ) + 1
        nodes.append(make_node(next_index, status="Provisioning"))
        nodes[-1]["status"] = "Healthy"
        nodes[-1]["last_heartbeat"] = utc_timestamp()

    elif action == "scale_down":
        active_nodes = [node for node in nodes if node["status"] != "Offline"]
        if len(active_nodes) <= SAFETY_CONFIG["min_nodes"]:
            return False, "Minimum node limit reached."
        removable = min(active_nodes, key=lambda node: (node["assigned_requests"], node["cpu"]))
        nodes = [node for node in nodes if node["name"] != removable["name"]]

    elif action == "replace_failed":
        if len(nodes) >= SAFETY_CONFIG["max_nodes"]:
            return False, "Maximum node limit prevents replacement."
        next_index = max(
            [int(node["name"].split()[-1]) for node in nodes if node["name"].split()[-1].isdigit()]
            or [len(nodes)]
        ) + 1
        nodes.append(make_node(next_index, status="Healthy"))

    else:
        return False, f"Unsupported scaling action: {action}"

    nodes, _, _ = distribute_workload(nodes, predicted_request_rate)
    valid, validation_reasons = validate_cluster(nodes, predicted_request_rate)

    if valid:
        st.session_state.cluster_nodes = nodes
        st.session_state.last_committed_nodes = copy.deepcopy(nodes)
        st.session_state.last_scale_time = utc_timestamp()
        st.session_state.pending_transaction["status"] = "Committed"
        st.session_state.consecutive_validation_failures = 0
        add_system_log(f"Scaling transaction committed: {action}.", result="Committed")
        persist_recovery_state()
        return True, "Transaction committed after health validation."

    st.session_state.consecutive_validation_failures += 1
    restore_snapshot(
        snapshot,
        initiator="Recovery Layer",
        reason="Automatic rollback after failed post-scaling validation.",
    )
    details = "; ".join(validation_reasons)
    add_system_log(f"Transaction rolled back: {details}", result="Rolled Back")
    return False, f"Validation failed. Rolled back: {details}"


# ==================================================
# Sidebar controls
# ==================================================
with st.sidebar:
    st.header("Security & Reliability")
    st.session_state.autoscaling_enabled = st.toggle(
        "Guarded autoscaling",
        value=st.session_state.autoscaling_enabled,
        help="All scaling operations use limits, cooldowns, snapshots, validation, and rollback.",
    )

    st.metric("Minimum Nodes", SAFETY_CONFIG["min_nodes"])
    st.metric("Maximum Nodes", SAFETY_CONFIG["max_nodes"])
    st.metric("Scale Cooldown", f"{SAFETY_CONFIG['scale_up_cooldown_seconds']}s")

    if st.button("↩️ Roll Back Last Change", use_container_width=True):
        if st.session_state.cluster_snapshots:
            success, message = restore_snapshot(
                st.session_state.cluster_snapshots[-1],
                initiator="Operator",
                reason="Manual rollback initiated by operator.",
            )
            if success:
                st.success(message)
            else:
                st.error(message)
            st.rerun()
        else:
            st.warning("No recovery snapshot is available yet.")

    if RECOVERY_FILE.exists():
        st.success("Persistent recovery state available")
    else:
        st.info("Recovery state will be created after the first committed change")


# ==================================================
# Simulation controls
# ==================================================
button_col1, button_col2, button_col3, button_col4 = st.columns(4)

with button_col1:
    if st.button("📈 Result-Day Spike", use_container_width=True):
        st.session_state.active_users += 5000
        st.session_state.current_event = "Result-Day Spike"
        add_system_log("Expected result-day traffic surge triggered.", initiator="Operator")

with button_col2:
    if st.button("⚠️ System Anomaly", use_container_width=True):
        st.session_state.inject_anomaly = True
        st.session_state.current_event = "System Anomaly"
        add_system_log("Unexpected system anomaly simulation triggered.", initiator="Operator")

with button_col3:
    if st.button("💥 Node Failure", use_container_width=True):
        st.session_state.simulate_node_failure = True
        st.session_state.current_event = "Node Failure"
        add_system_log("Node-failure simulation triggered.", initiator="Operator")

with button_col4:
    if st.button("🔄 Reset", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        if RECOVERY_FILE.exists():
            try:
                RECOVERY_FILE.unlink()
            except OSError:
                pass
        st.rerun()


# ==================================================
# Live workload simulation
# ==================================================
st.session_state.active_users += random.randint(-20, 60)
st.session_state.active_users = max(st.session_state.active_users, 50)
active_users = st.session_state.active_users

expected_request_rate = active_users * 2.0
expected_cpu_usage = 20 + active_users * 0.008
expected_memory_usage = 30 + active_users * 0.005
expected_response_time = 0.3 + active_users * 0.0004

request_rate = int(active_users * random.uniform(1.5, 2.5))
cpu_usage = min(100, expected_cpu_usage + random.uniform(-4, 4))
memory_usage = min(100, expected_memory_usage + random.uniform(-3, 3))
response_time = max(0.1, expected_response_time + random.uniform(-0.1, 0.1))

if st.session_state.inject_anomaly:
    cpu_usage = min(100, cpu_usage + random.uniform(30, 45))
    memory_usage = min(100, memory_usage + random.uniform(20, 35))
    response_time += random.uniform(2.0, 4.0)
    st.session_state.inject_anomaly = False

if st.session_state.simulate_node_failure:
    candidates = [node for node in st.session_state.cluster_nodes if node["status"] != "Offline"]
    if candidates:
        failed = max(candidates, key=lambda node: node.get("assigned_requests", 0.0))
        failed["status"] = "Offline"
        failed["last_heartbeat"] = utc_timestamp() - SAFETY_CONFIG["heartbeat_timeout_seconds"] - 1
        failed["assigned_requests"] = 0.0
        add_system_log(f"{failed['name']} heartbeat lost and node marked Offline.", result="Failure")
    st.session_state.simulate_node_failure = False

# Refresh heartbeats only for non-offline nodes.
st.session_state.cluster_nodes = refresh_heartbeats(st.session_state.cluster_nodes)


# ==================================================
# Prediction and anomaly detection
# ==================================================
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
    max(workload_model.predict(prediction_input[workload_features])[0], 0)
)
prediction_delta = predicted_request_rate - request_rate
prediction_direction = (
    "Increasing" if prediction_delta > 0 else "Decreasing" if prediction_delta < 0 else "Stable"
)

current_reading = {
    "Time": display_time(),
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
        IsolationForest(contamination=0.05, random_state=42),
    )
    anomaly_model.fit(training_data)
    anomaly_detected = anomaly_model.predict(latest_data)[0] == -1
    anomaly_status = "Anomaly Detected" if anomaly_detected else "Normal"

if st.session_state.current_event == "Result-Day Spike":
    anomaly_detected = False
    anomaly_status = "Expected Traffic Surge"


# ==================================================
# Risk and decision engine
# ==================================================
risk_score = 0
decision_reasons = []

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
    decision_reasons.append("XGBoost predicts more than 12,000 requests/min.")
elif predicted_request_rate >= 7000:
    risk_score += 12
    decision_reasons.append("XGBoost predicts more than 7,000 requests/min.")
elif prediction_delta >= 2500:
    risk_score += 8
    decision_reasons.append("Predicted demand rises by at least 2,500 requests/min.")
elif prediction_delta >= 1000:
    risk_score += 4
    decision_reasons.append("Predicted demand rises by at least 1,000 requests/min.")

if anomaly_detected:
    risk_score += 20
    decision_reasons.append("Isolation Forest detected abnormal behavior.")

risk_score = min(risk_score, 100)
if risk_score >= 70:
    risk_level = "HIGH"
    recommendation = "Scale Up"
    alert_message = "High overload risk detected. Additional resources are recommended."
elif risk_score >= 40:
    risk_level = "MEDIUM"
    recommendation = "Prepare Additional Resources"
    alert_message = "Demand is increasing. Prepare capacity and monitor the cluster closely."
else:
    risk_level = "LOW"
    recommendation = "Maintain Capacity"
    alert_message = "System is operating normally."

if anomaly_detected:
    recommendation = "Investigate System Anomaly"
    alert_message = "Automatic scaling is suspended until the anomaly is investigated."

if not decision_reasons:
    decision_reasons.append("All monitored values are within normal limits.")


# ==================================================
# Guarded autoscaling, fault recovery, and rollback
# ==================================================
pre_nodes, before_avg_cpu, before_avg_memory = distribute_workload(
    st.session_state.cluster_nodes,
    predicted_request_rate,
)
st.session_state.cluster_nodes = pre_nodes
before_active_nodes = [node for node in pre_nodes if node["status"] != "Offline"]
before_capacity = sum(node["capacity"] for node in before_active_nodes)

scale_action = "No scaling action"
scale_explanation = "Current capacity is sufficient."
transaction_status = "Idle"

failed_nodes = [node for node in pre_nodes if node["status"] == "Offline"]
remaining_cooldown = cooldown_remaining()

if failed_nodes and st.session_state.autoscaling_enabled and not anomaly_detected:
    if remaining_cooldown <= 0:
        success, message = run_scaling_transaction(
            "replace_failed",
            "A node heartbeat failed and replacement capacity is required.",
            predicted_request_rate,
        )
        scale_action = "Replace Failed Node"
        scale_explanation = message
        transaction_status = "Committed" if success else "Rolled Back"
    else:
        scale_action = "Failure Detected — Cooldown Active"
        scale_explanation = f"Replacement delayed for {remaining_cooldown:.0f}s by safety cooldown."
        transaction_status = "Blocked"

elif anomaly_detected:
    scale_action = "Autoscaling Paused"
    scale_explanation = "Anomaly investigation is prioritized before changing capacity."
    transaction_status = "Safety Block"

elif not st.session_state.autoscaling_enabled:
    scale_action = "Guarded Autoscaling Disabled"
    scale_explanation = "The system is monitoring and recommending actions only."
    transaction_status = "Manual"

else:
    needs_scale_up = (
        predicted_request_rate > before_capacity * 0.85
        or before_avg_cpu >= 80
        or risk_level == "HIGH"
    )

    low_demand = (
        risk_level == "LOW"
        and predicted_request_rate < before_capacity * 0.35
        and len(before_active_nodes) > SAFETY_CONFIG["min_nodes"]
    )

    if needs_scale_up:
        st.session_state.low_demand_count = 0
        if len(pre_nodes) >= SAFETY_CONFIG["max_nodes"]:
            scale_action = "Scale Up Blocked"
            scale_explanation = "Maximum node limit reached. Operator review required."
            transaction_status = "Safety Block"
        elif remaining_cooldown > 0:
            scale_action = "Scale Up Pending"
            scale_explanation = f"Safety cooldown active for {remaining_cooldown:.0f}s."
            transaction_status = "Cooldown"
        else:
            success, message = run_scaling_transaction(
                "scale_up",
                "Predicted demand or utilization exceeded the safe threshold.",
                predicted_request_rate,
            )
            scale_action = "Scale Up"
            scale_explanation = message
            transaction_status = "Committed" if success else "Rolled Back"

    elif low_demand:
        st.session_state.low_demand_count += 1
        required = SAFETY_CONFIG["low_demand_readings_for_scale_down"]
        if st.session_state.low_demand_count >= required:
            if remaining_cooldown > 0:
                scale_action = "Scale Down Pending"
                scale_explanation = f"Safety cooldown active for {remaining_cooldown:.0f}s."
                transaction_status = "Cooldown"
            else:
                success, message = run_scaling_transaction(
                    "scale_down",
                    "Demand remained low for the configured observation window.",
                    predicted_request_rate,
                )
                st.session_state.low_demand_count = 0
                scale_action = "Scale Down"
                scale_explanation = message
                transaction_status = "Committed" if success else "Rolled Back"
        else:
            scale_action = "Monitoring for Scale Down"
            scale_explanation = f"Low-demand reading {st.session_state.low_demand_count}/{required}."
            transaction_status = "Observing"
    else:
        st.session_state.low_demand_count = 0

post_nodes, after_avg_cpu, after_avg_memory = distribute_workload(
    st.session_state.cluster_nodes,
    predicted_request_rate,
)
st.session_state.cluster_nodes = post_nodes
active_post_nodes = [node for node in post_nodes if node["status"] != "Offline"]
after_capacity = sum(node["capacity"] for node in active_post_nodes)

# Persistent state is updated after each stable cycle.
persist_recovery_state()


# ==================================================
# Save current reading
# ==================================================
current_reading.update(
    {
        "Risk Score": risk_score,
        "Risk Level": risk_level,
        "Recommendation": recommendation,
        "Anomaly": 1 if anomaly_detected else 0,
        "Active Nodes": len(active_post_nodes),
        "Offline Nodes": len(post_nodes) - len(active_post_nodes),
        "Cluster Capacity": after_capacity,
        "Average Node CPU": round(after_avg_cpu, 2),
        "Scaling Action": scale_action,
        "Transaction Status": transaction_status,
    }
)

st.session_state.history.append(current_reading)
st.session_state.history = st.session_state.history[-120:]
data = pd.DataFrame(st.session_state.history)


# ==================================================
# Dashboard
# ==================================================
overview_tab, cluster_tab, safety_tab, model_tab, logs_tab = st.tabs(
    [
        "Overview",
        "Cluster & Recovery",
        "Security & Reliability",
        "Prediction & Detection",
        "Audit Logs",
    ]
)

with overview_tab:
    if st.session_state.recovery_notice:
        st.info(st.session_state.recovery_notice)
        st.session_state.recovery_notice = None

    if st.session_state.persistence_error:
        st.error(f"Recovery-state write failed: {st.session_state.persistence_error}")

    row1 = st.columns(6)
    row1[0].metric("Active Users", f"{active_users:,}")
    row1[1].metric("Current Requests", f"{request_rate:,}/min")
    row1[2].metric("Predicted Requests", f"{predicted_request_rate:,}/min", delta=f"{prediction_delta:+,}")
    row1[3].metric("Risk", f"{risk_score}%")
    row1[4].metric("Healthy Nodes", len(active_post_nodes))
    row1[5].metric("Offline Nodes", len(post_nodes) - len(active_post_nodes))

    if risk_level == "HIGH":
        st.error(f"Risk Level: {risk_level} — {alert_message}")
    elif risk_level == "MEDIUM":
        st.warning(f"Risk Level: {risk_level} — {alert_message}")
    else:
        st.success(f"Risk Level: {risk_level} — {alert_message}")

    action_cols = st.columns(3)
    action_cols[0].metric("Current Action", scale_action)
    action_cols[1].metric("Transaction", transaction_status)
    action_cols[2].metric("Cluster Capacity", f"{after_capacity:,.0f}/min")
    st.caption(scale_explanation)

    with st.expander("Decision explanation", expanded=True):
        for reason in decision_reasons:
            st.write(f"• {reason}")

    st.subheader("Live Monitoring")
    st.line_chart(data, x="Time", y=["Request Rate", "Predicted Request Rate"])
    st.line_chart(data, x="Time", y=["CPU Usage", "Memory Usage"])
    st.line_chart(data, x="Time", y="Risk Score")

with cluster_tab:
    st.subheader("Cluster State")

    node_frame = pd.DataFrame(post_nodes)
    node_frame["Heartbeat Age"] = node_frame["last_heartbeat"].apply(
        lambda ts: round(max(0.0, utc_timestamp() - float(ts)), 1)
    )
    node_frame = node_frame.rename(
        columns={
            "name": "Node",
            "capacity": "Capacity",
            "assigned_requests": "Assigned Requests",
            "cpu": "CPU Usage",
            "memory": "Memory Usage",
            "status": "Status",
            "health_score": "Health Score",
        }
    )

    st.dataframe(
        node_frame[
            [
                "Node",
                "Status",
                "Assigned Requests",
                "Capacity",
                "CPU Usage",
                "Memory Usage",
                "Health Score",
                "Heartbeat Age",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.bar_chart(node_frame, x="Node", y="Assigned Requests")
    st.bar_chart(node_frame, x="Node", y=["CPU Usage", "Memory Usage"])

    comparison_data = pd.DataFrame(
        {
            "State": ["Before", "After"],
            "Healthy Nodes": [len(before_active_nodes), len(active_post_nodes)],
            "Capacity": [before_capacity, after_capacity],
            "Average CPU": [round(before_avg_cpu, 2), round(after_avg_cpu, 2)],
            "Average Memory": [round(before_avg_memory, 2), round(after_avg_memory, 2)],
        }
    )
    st.subheader("Before vs After")
    st.dataframe(comparison_data, use_container_width=True, hide_index=True)

    st.subheader("Recovery Snapshots")
    if st.session_state.cluster_snapshots:
        snapshot_frame = pd.DataFrame(
            [
                {
                    "Time": snapshot["time"],
                    "Action": snapshot["action"],
                    "Reason": snapshot["reason"],
                    "Node Count": len(snapshot["nodes"]),
                }
                for snapshot in reversed(st.session_state.cluster_snapshots)
            ]
        )
        st.dataframe(snapshot_frame, use_container_width=True, hide_index=True)
    else:
        st.info("Snapshots are created before cluster-changing transactions.")

with safety_tab:
    st.subheader("Guardrails")
    guardrails = pd.DataFrame(
        [
            ["Minimum nodes", SAFETY_CONFIG["min_nodes"], "Prevents total capacity collapse"],
            ["Maximum nodes", SAFETY_CONFIG["max_nodes"], "Prevents runaway scaling and cost growth"],
            ["Scale-up cooldown", f"{SAFETY_CONFIG['scale_up_cooldown_seconds']}s", "Prevents scaling thrashing"],
            ["Scale-down cooldown", f"{SAFETY_CONFIG['scale_down_cooldown_seconds']}s", "Avoids premature capacity removal"],
            ["Heartbeat timeout", f"{SAFETY_CONFIG['heartbeat_timeout_seconds']}s", "Detects failed or unreachable nodes"],
            ["Snapshot history", SAFETY_CONFIG["max_snapshot_history"], "Supports controlled rollback"],
        ],
        columns=["Control", "Value", "Purpose"],
    )
    st.dataframe(guardrails, use_container_width=True, hide_index=True)

    st.subheader("Transactional Scaling Workflow")
    st.code(
        "Request → Safety checks → Snapshot → Apply change → Health validation → Commit or Rollback",
        language="text",
    )

    safety_cols = st.columns(4)
    safety_cols[0].metric("Autoscaling", "Enabled" if st.session_state.autoscaling_enabled else "Disabled")
    safety_cols[1].metric("Cooldown Remaining", f"{cooldown_remaining():.0f}s")
    safety_cols[2].metric("Snapshots", len(st.session_state.cluster_snapshots))
    safety_cols[3].metric("Validation Failures", st.session_state.consecutive_validation_failures)

    if st.session_state.pending_transaction:
        st.json(st.session_state.pending_transaction)
    else:
        st.info("No scaling transaction is currently pending.")

    st.subheader("Persistent Recovery")
    st.write(
        "The last committed cluster state, snapshots, cooldown state, and audit logs are saved "
        "atomically to `recovery_state.json`. On restart, the app validates and restores that state."
    )

with model_tab:
    st.subheader("XGBoost Workload Prediction")
    prediction_cols = st.columns(3)
    prediction_cols[0].metric("Current", f"{request_rate:,}/min")
    prediction_cols[1].metric("Predicted", f"{predicted_request_rate:,}/min")
    prediction_cols[2].metric("Trend", prediction_direction)

    st.subheader("Isolation Forest Anomaly Detection")
    if anomaly_status == "Anomaly Detected":
        st.error("Unexpected system anomaly detected. Automatic scaling is suspended.")
    elif anomaly_status == "Expected Traffic Surge":
        st.warning("Traffic is high, but metric relationships match an expected surge.")
    elif anomaly_status == "Normal":
        st.success("System behavior is normal.")
    else:
        remaining = max(20 - len(previous_data), 0)
        st.info(f"Collecting baseline data: {remaining} readings remaining.")

    visible_columns = [
        "Time",
        "Event",
        "Active Users",
        "Request Rate",
        "Predicted Request Rate",
        "CPU Usage",
        "Memory Usage",
        "Response Time",
        "Risk Score",
        "Risk Level",
        "Active Nodes",
        "Offline Nodes",
        "Scaling Action",
        "Transaction Status",
        "Anomaly",
    ]
    st.subheader("Recent Readings")
    st.dataframe(data[visible_columns].tail(12), use_container_width=True, hide_index=True)

with logs_tab:
    st.subheader("Immutable-Style Audit Trail")
    if st.session_state.system_logs:
        logs_frame = pd.DataFrame(st.session_state.system_logs)
        logs_frame = logs_frame[["time", "initiator", "result", "message"]].rename(
            columns={
                "time": "Time",
                "initiator": "Initiator",
                "result": "Result",
                "message": "Event",
            }
        )
        st.dataframe(logs_frame.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button(
            "Download Audit Log",
            data=logs_frame.to_csv(index=False).encode("utf-8"),
            file_name="claude9_audit_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No system actions recorded yet.")


# Return one-time event label to normal after recording it.
st.session_state.current_event = "Normal Traffic"

# Refresh once per second.
time.sleep(1)
st.rerun()
