"""All Streamlit presentation components for the Claude9 dashboard."""

from typing import Any, MutableMapping

import pandas as pd
import streamlit as st

from config import (
    ANOMALY_BASELINE_READINGS,
    FORECAST_GUARD_CONFIG,
    RECOVERY_FILE,
    SAFETY_CONFIG,
)
from forecast_scorecard_guard import (
    get_forecast_guard_summary,
    get_forecast_scorecard_data,
    get_scaling_guard_status,
)
from recovery import restore_snapshot
from state import reset_application_state
from utils import add_system_log, utc_timestamp


def render_sidebar(state: MutableMapping[str, Any]) -> None:
    """Render security settings and manual recovery controls."""
    with st.sidebar:
        st.header("Security & Reliability")
        state["autoscaling_enabled"] = st.toggle(
            "Guarded autoscaling",
            value=state["autoscaling_enabled"],
            help=(
                "All scaling operations use limits, cooldowns, snapshots, "
                "validation, and rollback."
            ),
        )

        st.metric("Minimum Nodes", SAFETY_CONFIG["min_nodes"])
        st.metric("Maximum Nodes", SAFETY_CONFIG["max_nodes"])
        st.metric(
            "Scale Cooldown",
            f"{SAFETY_CONFIG['scale_up_cooldown_seconds']}s",
        )

        if st.button("↩️ Roll Back Last Change", width="stretch"):
            if state["cluster_snapshots"]:
                success, message = restore_snapshot(
                    state,
                    state["cluster_snapshots"][-1],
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
            st.info(
                "Recovery state will be created after the first committed change"
            )


def render_simulation_controls(state: MutableMapping[str, Any]) -> None:
    """Render demo event controls."""
    button_col1, button_col2, button_col3, button_col4 = st.columns(4)

    with button_col1:
        if st.button("📈 Result-Day Spike", width="stretch"):
            state["active_users"] += 5000
            state["current_event"] = "Result-Day Spike"
            add_system_log(
                state,
                "Expected result-day traffic surge triggered.",
                initiator="Operator",
            )

    with button_col2:
        if st.button("⚠️ System Anomaly", width="stretch"):
            state["inject_anomaly"] = True
            state["current_event"] = "System Anomaly"
            add_system_log(
                state,
                "Unexpected system anomaly simulation triggered.",
                initiator="Operator",
            )

    with button_col3:
        if st.button("💥 Node Failure", width="stretch"):
            state["simulate_node_failure"] = True
            state["current_event"] = "Node Failure"
            add_system_log(
                state,
                "Node-failure simulation triggered.",
                initiator="Operator",
            )

    with button_col4:
        if st.button("🔄 Reset", width="stretch"):
            reset_application_state()
            st.rerun()


def render_dashboard(
    state: MutableMapping[str, Any],
    metrics: dict[str, float | int],
    prediction: dict[str, Any],
    anomaly: dict[str, Any],
    risk: dict[str, Any],
    scaling: dict[str, Any],
    data: pd.DataFrame,
) -> None:
    """Render all five dashboard tabs using the current cycle's results."""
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
        _render_overview(state, metrics, prediction, risk, scaling, data)
    with cluster_tab:
        _render_cluster(state, scaling)
    with safety_tab:
        _render_safety(state)
    with model_tab:
        _render_models(state, prediction, anomaly, data)
    with logs_tab:
        _render_logs(state)


def _render_overview(
    state: MutableMapping[str, Any],
    metrics: dict[str, float | int],
    prediction: dict[str, Any],
    risk: dict[str, Any],
    scaling: dict[str, Any],
    data: pd.DataFrame,
) -> None:
    if state["recovery_notice"]:
        st.info(state["recovery_notice"])
        state["recovery_notice"] = None

    if state["persistence_error"]:
        st.error(f"Recovery-state write failed: {state['persistence_error']}")

    active_post_nodes = scaling["active_post_nodes"]
    post_nodes = scaling["post_nodes"]

    row1 = st.columns(6)
    row1[0].metric("Active Users", f"{int(metrics['active_users']):,}")
    row1[1].metric("Current Requests", f"{int(metrics['request_rate']):,}/min")
    row1[2].metric(
        "Predicted Requests",
        f"{prediction['predicted_request_rate']:,}/min",
        delta=f"{prediction['prediction_delta']:+,}",
    )
    row1[3].metric("Risk", f"{risk['risk_score']}%")
    row1[4].metric("Healthy Nodes", len(active_post_nodes))
    row1[5].metric("Offline Nodes", len(post_nodes) - len(active_post_nodes))

    if risk["risk_level"] == "HIGH":
        st.error(
            f"Risk Level: {risk['risk_level']} — {risk['alert_message']}"
        )
    elif risk["risk_level"] == "MEDIUM":
        st.warning(
            f"Risk Level: {risk['risk_level']} — {risk['alert_message']}"
        )
    else:
        st.success(
            f"Risk Level: {risk['risk_level']} — {risk['alert_message']}"
        )

    action_cols = st.columns(3)
    action_cols[0].metric("Current Action", scaling["scale_action"])
    action_cols[1].metric("Transaction", scaling["transaction_status"])
    action_cols[2].metric(
        "Cluster Capacity",
        f"{scaling['after_capacity']:,.0f}/min",
    )

    st.markdown("**Action Reason**")
    st.info(scaling["action_reason"])
    if scaling["scale_explanation"] != scaling["action_reason"]:
        st.caption(scaling["scale_explanation"])

    forecast_summary = get_forecast_guard_summary(state)
    st.subheader("Forecast Scorecard & Scaling Guard")
    forecast_cols = st.columns(4)
    accuracy = forecast_summary["rolling_accuracy"]
    forecast_cols[0].metric(
        "Forecast Accuracy",
        "Collecting" if accuracy is None else f"{accuracy:.2f}%",
    )
    forecast_cols[1].metric(
        "Verified Forecasts",
        forecast_summary["initial_verification_progress"],
    )
    forecast_cols[2].metric(
        "Forecast Trust",
        forecast_summary["trust_status"],
    )
    forecast_cols[3].metric(
        "AI Autonomy",
        forecast_summary["autonomy_level"].replace("_", " "),
    )

    guard = forecast_summary["scaling_guard"]
    if guard["active"]:
        st.warning(
            f"Scaling Guard ACTIVE — {guard['remaining_seconds']:.0f}s remaining "
            f"after {guard['last_scale_action']}."
        )
    else:
        st.success("Scaling Guard CLEAR — a new scale-up/down action may execute.")

    with st.expander("Decision explanation", expanded=True):
        for reason in risk["decision_reasons"]:
            st.write(f"• {reason}")

    st.subheader("Live Monitoring")
    st.line_chart(data, x="Time", y=["Request Rate", "Predicted Request Rate"])
    st.line_chart(data, x="Time", y=["CPU Usage", "Memory Usage"])
    st.line_chart(data, x="Time", y="Risk Score")


def _render_cluster(
    state: MutableMapping[str, Any], scaling: dict[str, Any]
) -> None:
    st.subheader("Cluster State")

    node_frame = pd.DataFrame(scaling["post_nodes"])
    node_frame["Heartbeat Age"] = node_frame["last_heartbeat"].apply(
        lambda timestamp: round(max(0.0, utc_timestamp() - float(timestamp)), 1)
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
        width="stretch",
        hide_index=True,
    )

    st.bar_chart(node_frame, x="Node", y="Assigned Requests")
    st.bar_chart(node_frame, x="Node", y=["CPU Usage", "Memory Usage"])

    comparison_data = pd.DataFrame(
        {
            "State": ["Before", "After"],
            "Healthy Nodes": [
                len(scaling["before_active_nodes"]),
                len(scaling["active_post_nodes"]),
            ],
            "Capacity": [
                scaling["before_capacity"],
                scaling["after_capacity"],
            ],
            "Average CPU": [
                round(scaling["before_avg_cpu"], 2),
                round(scaling["after_avg_cpu"], 2),
            ],
            "Average Memory": [
                round(scaling["before_avg_memory"], 2),
                round(scaling["after_avg_memory"], 2),
            ],
        }
    )
    st.subheader("Before vs After")
    st.dataframe(comparison_data, width="stretch", hide_index=True)

    st.subheader("Recovery Snapshots")
    if state["cluster_snapshots"]:
        snapshot_frame = pd.DataFrame(
            [
                {
                    "Time": snapshot["time"],
                    "Action": snapshot["action"],
                    "Reason": snapshot["reason"],
                    "Node Count": len(snapshot["nodes"]),
                }
                for snapshot in reversed(state["cluster_snapshots"])
            ]
        )
        st.dataframe(snapshot_frame, width="stretch", hide_index=True)
    else:
        st.info("Snapshots are created before cluster-changing transactions.")


def _render_safety(state: MutableMapping[str, Any]) -> None:
    st.subheader("Guardrails")
    guardrails = pd.DataFrame(
        [
            [
                "Minimum nodes",
                str(SAFETY_CONFIG["min_nodes"]),
                "Prevents total capacity collapse",
            ],
            [
                "Maximum nodes",
                str(SAFETY_CONFIG["max_nodes"]),
                "Prevents runaway scaling and cost growth",
            ],
            [
                "Scale-up cooldown",
                f"{SAFETY_CONFIG['scale_up_cooldown_seconds']}s",
                "Prevents scaling thrashing",
            ],
            [
                "Scale-down cooldown",
                f"{SAFETY_CONFIG['scale_down_cooldown_seconds']}s",
                "Avoids premature capacity removal",
            ],
            [
                "Challenge scaling guard",
                f"{FORECAST_GUARD_CONFIG['scaling_guard_cooldown_seconds']}s",
                "Blocks rapid repeated or reversing scale actions",
            ],
            [
                "Assisted-mode threshold",
                f"{FORECAST_GUARD_CONFIG['assisted_mode_threshold']:.0f}%",
                "Keeps forecasts advisory while confidence is moderate",
            ],
            [
                "Autonomous-mode threshold",
                f"{FORECAST_GUARD_CONFIG['trust_threshold']:.0f}%",
                "Allows trusted forecasts to trigger predictive scaling",
            ],
            [
                "Heartbeat timeout",
                f"{SAFETY_CONFIG['heartbeat_timeout_seconds']}s",
                "Detects failed or unreachable nodes",
            ],
            [
                "Snapshot history",
                str(SAFETY_CONFIG["max_snapshot_history"]),
                "Supports controlled rollback",
            ],
        ],
        columns=["Control", "Value", "Purpose"],
    )
    st.dataframe(guardrails, width="stretch", hide_index=True)

    st.subheader("Transactional Scaling Workflow")
    st.code(
        "Request → Safety checks → Snapshot → Apply change → Health validation → Commit or Rollback",
        language="text",
    )

    guard_status = get_scaling_guard_status(state)
    safety_cols = st.columns(4)
    safety_cols[0].metric(
        "Autoscaling",
        "Enabled" if state["autoscaling_enabled"] else "Disabled",
    )
    safety_cols[1].metric(
        "Scaling Guard",
        guard_status["status"],
        delta=(
            f"{guard_status['remaining_seconds']:.0f}s remaining"
            if guard_status["active"]
            else None
        ),
    )
    safety_cols[2].metric("Snapshots", len(state["cluster_snapshots"]))
    safety_cols[3].metric(
        "Blocked Actions",
        guard_status["blocked_action_count"],
    )

    st.subheader("Scaling Guard — Blocked Actions")
    blocked_actions = state.get("blocked_scaling_actions", [])
    if blocked_actions:
        blocked_frame = pd.DataFrame(blocked_actions)
        visible_blocked = blocked_frame[
            [
                "time",
                "attempted_action",
                "result",
                "block_type",
                "reason",
                "remaining_seconds",
            ]
        ].rename(
            columns={
                "time": "Time",
                "attempted_action": "Attempt",
                "result": "Result",
                "block_type": "Blocked By",
                "reason": "Reason",
                "remaining_seconds": "Guard Remaining (s)",
            }
        )
        st.dataframe(
            visible_blocked.iloc[::-1].head(20),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No scaling actions have been blocked yet.")

    if state["pending_transaction"]:
        st.json(state["pending_transaction"])
    else:
        st.info("No scaling transaction is currently pending.")

    st.subheader("Persistent Recovery")
    st.write(
        "The last committed cluster state, snapshots, forecast scorecard history, "
        "forecast trust state, scaling-guard history, and audit logs are saved "
        "atomically to `recovery_state.json`. On restart, the app validates and restores that state."
    )


def _render_models(
    state: MutableMapping[str, Any],
    prediction: dict[str, Any],
    anomaly: dict[str, Any],
    data: pd.DataFrame,
) -> None:
    st.subheader("XGBoost Workload Prediction")
    prediction_cols = st.columns(3)
    current_request_rate = int(prediction["current_reading"]["Request Rate"])
    prediction_cols[0].metric("Current", f"{current_request_rate:,}/min")
    prediction_cols[1].metric(
        "Predicted",
        f"{prediction['predicted_request_rate']:,}/min",
    )
    prediction_cols[2].metric("Trend", prediction["prediction_direction"])

    st.subheader("Forecast Scorecard")
    summary = get_forecast_guard_summary(state)
    score_cols = st.columns(4)
    score_cols[0].metric(
        "Rolling Accuracy",
        (
            "Collecting"
            if summary["rolling_accuracy"] is None
            else f"{summary['rolling_accuracy']:.2f}%"
        ),
    )
    score_cols[1].metric(
        "Mean Absolute Error",
        (
            "Collecting"
            if summary["mean_absolute_error"] is None
            else f"{summary['mean_absolute_error']:,.0f} req/min"
        ),
    )
    score_cols[2].metric(
        "Verified",
        summary["initial_verification_progress"],
    )
    score_cols[3].metric(
        "AI Autonomy",
        summary["autonomy_level"].replace("_", " "),
    )

    if summary["trust_status"] == "UNVERIFIED":
        st.info(
            "The first five forecasts are verification-only. Claude9 stays in SAFE MODE; "
            "forecast-driven scaling is advisory while reactive scaling from actual metrics remains active."
        )
    elif summary["autonomy_level"] == "AUTONOMOUS_MODE":
        st.success(
            f"Claude9 is in AUTONOMOUS MODE because rolling forecast accuracy is at or above "
            f"{summary['trust_threshold']:.0f}%. Trusted forecasts may trigger predictive scaling."
        )
    elif summary["autonomy_level"] == "ASSISTED_MODE":
        st.warning(
            f"Claude9 is in ASSISTED MODE. Forecast accuracy is between "
            f"{summary['assisted_mode_threshold']:.0f}% and {summary['trust_threshold']:.0f}%; "
            "predictions remain active as recommendations, while reactive scaling continues autonomously."
        )
    else:
        st.warning(
            f"Claude9 is in SAFE MODE because rolling forecast accuracy is below "
            f"{summary['assisted_mode_threshold']:.0f}%. Forecasts keep running and being scored, "
            "but only actual-metric reactive scaling may execute automatically."
        )

    scorecard_rows = get_forecast_scorecard_data(state)
    if scorecard_rows:
        scorecard_frame = pd.DataFrame(scorecard_rows)
        st.dataframe(
            scorecard_frame.iloc[::-1].head(20),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Waiting for the first forecast to be verified by the next actual reading.")

    st.subheader("Isolation Forest Anomaly Detection")
    anomaly_status = anomaly["anomaly_status"]
    if anomaly_status == "Anomaly Detected":
        st.error(
            "Unexpected system anomaly detected. Automatic scaling is suspended."
        )
    elif anomaly_status == "Expected Traffic Surge":
        st.warning(
            "Traffic is high, but metric relationships match an expected surge."
        )
    elif anomaly_status == "Normal":
        st.success("System behavior is normal.")
    else:
        remaining = max(
            ANOMALY_BASELINE_READINGS - len(prediction["previous_data"]),
            0,
        )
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
        "Forecast Trust",
        "AI Autonomy",
        "Predictive Ops",
        "Forecast Accuracy",
        "Action Reason",
        "Anomaly",
    ]
    st.subheader("Recent Readings")
    st.dataframe(
        data[visible_columns].tail(12),
        width="stretch",
        hide_index=True,
    )


def _render_logs(state: MutableMapping[str, Any]) -> None:
    st.subheader("Immutable-Style Audit Trail")
    if state["system_logs"]:
        logs_frame = pd.DataFrame(state["system_logs"])
        logs_frame = logs_frame[
            ["time", "initiator", "result", "message"]
        ].rename(
            columns={
                "time": "Time",
                "initiator": "Initiator",
                "result": "Result",
                "message": "Event",
            }
        )
        st.dataframe(
            logs_frame.iloc[::-1],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download Audit Log",
            data=logs_frame.to_csv(index=False).encode("utf-8"),
            file_name="claude9_audit_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No system actions recorded yet.")
