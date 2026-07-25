"""Streamlit session-state initialization and guarded scaling orchestration."""

import copy
from pathlib import Path
from typing import Any, MutableMapping

import streamlit as st

from cluster import apply_scaling_action, distribute_workload, validate_cluster
from config import HISTORY_LIMIT, RECOVERY_FILE, SAFETY_CONFIG
from forecast_scorecard_guard import (
    check_scaling_guard,
    evaluate_forecast_trust,
    generate_action_reason,
    initialize_forecast_guard_state,
    is_predictive_scaling_allowed,
    log_blocked_scaling_action,
    record_successful_scaling_action,
)
from recovery import (
    create_snapshot,
    load_recovery_state,
    persist_recovery_state,
    restore_snapshot,
)
from utils import add_system_log, utc_timestamp


def initialize_session_state() -> None:
    """Initialize Streamlit state, restoring persistent data when available."""
    recovered, recovery_message = load_recovery_state()
    defaults: dict[str, Any] = {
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
        # Forecast Scorecard & Scaling Guard persisted state.
        "forecast_history": recovered.get("forecast_history", []),
        "forecast_total_scored": recovered.get("forecast_total_scored", 0),
        "forecast_trust_status": recovered.get(
            "forecast_trust_status", "UNVERIFIED"
        ),
        "autonomy_level": recovered.get("autonomy_level", "SAFE_MODE"),
        "predictive_ops_enabled": recovered.get("predictive_ops_enabled", False),
        "blocked_scaling_actions": recovered.get("blocked_scaling_actions", []),
        "last_scale_action": recovered.get("last_scale_action"),
        "last_scale_action_time": recovered.get("last_scale_action_time", 0.0),
        "current_action_reason": recovered.get(
            "current_action_reason",
            "No scaling advice has been produced yet.",
        ),
        # A pending forecast is deliberately not restored across process restarts.
        "pending_forecast": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    initialize_forecast_guard_state(st.session_state)
    evaluate_forecast_trust(st.session_state)


def reset_application_state(recovery_file: Path = RECOVERY_FILE) -> None:
    """Clear session state and remove persistent recovery data."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if recovery_file.exists():
        try:
            recovery_file.unlink()
        except OSError:
            pass


def run_scaling_transaction(
    state: MutableMapping[str, Any],
    action: str,
    reason: str,
    validation_request_rate: float,
) -> tuple[bool, str]:
    """Run snapshot -> mutation -> validation -> commit/rollback."""
    snapshot = create_snapshot(state, reason, action)
    state["pending_transaction"] = {
        "action": action,
        "reason": reason,
        "snapshot_id": snapshot["id"],
        "status": "Started",
    }
    add_system_log(
        state,
        f"Scaling transaction started: {action}. Snapshot created.",
        result="Started",
    )

    proposed_nodes, error = apply_scaling_action(state["cluster_nodes"], action)
    if error or proposed_nodes is None:
        state["pending_transaction"]["status"] = "Blocked"
        add_system_log(
            state,
            f"Scaling transaction blocked: {error}",
            result="Blocked",
        )
        persist_recovery_state(state)
        return False, error or "Scaling action could not be applied."

    proposed_nodes, _, _ = distribute_workload(
        proposed_nodes, validation_request_rate
    )
    valid, validation_reasons = validate_cluster(
        proposed_nodes, validation_request_rate
    )

    if valid:
        state["cluster_nodes"] = proposed_nodes
        state["last_committed_nodes"] = copy.deepcopy(proposed_nodes)
        state["last_scale_time"] = utc_timestamp()
        state["pending_transaction"]["status"] = "Committed"
        state["consecutive_validation_failures"] = 0
        record_successful_scaling_action(state, action)
        add_system_log(
            state,
            f"Scaling transaction committed: {action}.",
            result="Committed",
        )
        persist_recovery_state(state)
        return True, "Transaction committed after health validation."

    state["consecutive_validation_failures"] += 1
    restore_snapshot(
        state,
        snapshot,
        initiator="Recovery Layer",
        reason="Automatic rollback after failed post-scaling validation.",
    )
    details = "; ".join(validation_reasons)
    add_system_log(
        state,
        f"Transaction rolled back: {details}",
        result="Rolled Back",
    )
    persist_recovery_state(state)
    return False, f"Validation failed. Rolled back: {details}"


def _attempt_guarded_scale(
    state: MutableMapping[str, Any],
    *,
    action: str,
    action_reason: str,
    validation_request_rate: float,
) -> tuple[bool, str, str]:
    """Apply the challenge Scaling Guard before a scale-up/down transaction."""
    guard = check_scaling_guard(state, action)
    if not guard["allowed"]:
        reason = generate_action_reason(
            action,
            {"trigger": "guard_blocked", "guard_reason": guard["reason"]},
        )
        state["current_action_reason"] = reason
        log_blocked_scaling_action(
            state,
            action,
            reason,
            block_type="Scaling Guard",
            remaining_seconds=float(guard["remaining_seconds"]),
        )
        return False, reason, "Guard Block"

    success, message = run_scaling_transaction(
        state,
        action,
        action_reason,
        validation_request_rate,
    )
    if success:
        state["current_action_reason"] = action_reason
        return True, message, "Committed"

    state["current_action_reason"] = generate_action_reason(
        action,
        {"trigger": "transaction_failed"},
    )
    return False, message, "Rolled Back"


def run_guarded_autoscaling(
    state: MutableMapping[str, Any],
    predicted_request_rate: float,
    risk_level: str,
    anomaly_detected: bool,
    *,
    current_request_rate: float | None = None,
    cpu_usage: float | None = None,
    memory_usage: float | None = None,
    response_time: float | None = None,
) -> dict[str, Any]:
    """Evaluate reactive/predictive demand and execute safe scaling.

    Compatibility notes:
    - The original first four parameters are preserved.
    - New live-metric keyword arguments let the trust gate cleanly separate
      reactive scaling from forecast-driven predictive scaling.
    - If callers omit the new metrics, conservative fallbacks preserve legacy
      behavior rather than raising an exception.
    """
    del risk_level  # Risk remains a dashboard signal, not direct scaling authority.

    actual_request_rate = float(
        predicted_request_rate
        if current_request_rate is None
        else current_request_rate
    )
    cpu = float(0.0 if cpu_usage is None else cpu_usage)
    memory = float(0.0 if memory_usage is None else memory_usage)
    latency = float(0.0 if response_time is None else response_time)

    trust = evaluate_forecast_trust(state)
    predictive_allowed = is_predictive_scaling_allowed(state)

    # Before trust is earned, cluster control is driven by actual demand only.
    # Once trusted, predicted demand may be used proactively.
    control_request_rate = (
        float(predicted_request_rate)
        if predictive_allowed
        else actual_request_rate
    )

    pre_nodes, before_avg_cpu, before_avg_memory = distribute_workload(
        state["cluster_nodes"], control_request_rate
    )
    state["cluster_nodes"] = pre_nodes
    before_active_nodes = [
        node for node in pre_nodes if node["status"] != "Offline"
    ]
    before_capacity = sum(node["capacity"] for node in before_active_nodes)

    scale_action = "No scaling action"
    scale_explanation = "Current capacity is sufficient."
    transaction_status = "Idle"

    failed_nodes = [node for node in pre_nodes if node["status"] == "Offline"]

    if failed_nodes and state["autoscaling_enabled"] and not anomaly_detected:
        failed_name = str(failed_nodes[0].get("name", "A cluster node"))
        action_reason = generate_action_reason(
            "replace_failed",
            {"trigger": "node_failure", "node_name": failed_name},
        )
        # Fault replacement is recovery, not up/down capacity thrashing, so the
        # challenge Scaling Guard does not block it.
        success, message = run_scaling_transaction(
            state,
            "replace_failed",
            action_reason,
            max(actual_request_rate, control_request_rate),
        )
        state["current_action_reason"] = action_reason
        scale_action = "Replace Failed Node"
        scale_explanation = message
        transaction_status = "Committed" if success else "Rolled Back"

    elif anomaly_detected:
        action_reason = generate_action_reason(
            "hold_scaling", {"trigger": "anomaly"}
        )
        state["current_action_reason"] = action_reason
        scale_action = "Autoscaling Paused"
        scale_explanation = action_reason
        transaction_status = "Safety Block"

    elif not state["autoscaling_enabled"]:
        action_reason = generate_action_reason(
            "maintain", {"trigger": "autoscaling_disabled"}
        )
        state["current_action_reason"] = action_reason
        scale_action = "Guarded Autoscaling Disabled"
        scale_explanation = action_reason
        transaction_status = "Manual"

    else:
        current_capacity_percent = (
            (actual_request_rate / before_capacity) * 100.0
            if before_capacity > 0
            else 100.0
        )
        predicted_capacity_percent = (
            (float(predicted_request_rate) / before_capacity) * 100.0
            if before_capacity > 0
            else 100.0
        )

        # Actual/live signals always retain authority, even while forecasts are
        # UNVERIFIED or DEGRADED.
        reactive_trigger: str | None = None
        if current_capacity_percent >= 85.0:
            reactive_trigger = "reactive_demand"
        elif cpu >= 85.0:
            reactive_trigger = "reactive_cpu"
        elif memory >= 85.0:
            reactive_trigger = "reactive_memory"
        elif latency >= 3.0:
            reactive_trigger = "reactive_latency"

        predictive_pressure = predicted_capacity_percent >= 85.0

        if reactive_trigger is not None:
            state["low_demand_count"] = 0
            reason_signals = {
                "trigger": reactive_trigger,
                "current_capacity_percent": current_capacity_percent,
                "cpu_usage": cpu,
                "memory_usage": memory,
                "response_time": latency,
            }
            action_reason = generate_action_reason("scale_up", reason_signals)

            if len(pre_nodes) >= SAFETY_CONFIG["max_nodes"]:
                action_reason = generate_action_reason(
                    "scale_up", {"trigger": "max_nodes"}
                )
                state["current_action_reason"] = action_reason
                log_blocked_scaling_action(
                    state,
                    "scale_up",
                    action_reason,
                    block_type="Safety Limit",
                )
                scale_action = "Scale Up Blocked"
                scale_explanation = action_reason
                transaction_status = "Safety Block"
            else:
                success, message, status = _attempt_guarded_scale(
                    state,
                    action="scale_up",
                    action_reason=action_reason,
                    validation_request_rate=actual_request_rate,
                )
                scale_action = "Scale Up" if success else "Scale Up Blocked"
                scale_explanation = message
                transaction_status = status

        elif predictive_pressure:
            state["low_demand_count"] = 0

            if not predictive_allowed:
                if state["forecast_trust_status"] == "UNVERIFIED":
                    trigger = "forecast_unverified"
                elif state.get("autonomy_level") == "ASSISTED_MODE":
                    trigger = "forecast_assisted"
                else:
                    trigger = "forecast_safe"
                action_reason = generate_action_reason(
                    "scale_up",
                    {
                        "trigger": trigger,
                        "verification_progress": trust[
                            "initial_verification_progress"
                        ],
                        "rolling_accuracy": trust["rolling_accuracy"],
                    },
                )
                state["current_action_reason"] = action_reason
                log_blocked_scaling_action(
                    state,
                    "scale_up",
                    action_reason,
                    block_type="Forecast Trust Gate",
                )
                scale_action = "Predictive Scale Up Blocked"
                scale_explanation = action_reason
                transaction_status = "Trust Gate"

            elif len(pre_nodes) >= SAFETY_CONFIG["max_nodes"]:
                action_reason = generate_action_reason(
                    "scale_up", {"trigger": "max_nodes"}
                )
                state["current_action_reason"] = action_reason
                log_blocked_scaling_action(
                    state,
                    "scale_up",
                    action_reason,
                    block_type="Safety Limit",
                )
                scale_action = "Scale Up Blocked"
                scale_explanation = action_reason
                transaction_status = "Safety Block"

            else:
                action_reason = generate_action_reason(
                    "scale_up",
                    {
                        "trigger": "predictive_scale_up",
                        "predicted_capacity_percent": predicted_capacity_percent,
                    },
                )
                success, message, status = _attempt_guarded_scale(
                    state,
                    action="scale_up",
                    action_reason=action_reason,
                    validation_request_rate=float(predicted_request_rate),
                )
                scale_action = "Scale Up" if success else "Scale Up Blocked"
                scale_explanation = message
                transaction_status = status

        else:
            low_demand = (
                current_capacity_percent < 35.0
                and cpu < 60.0
                and memory < 70.0
                and latency < 1.5
                and len(before_active_nodes) > SAFETY_CONFIG["min_nodes"]
            )

            if low_demand:
                state["low_demand_count"] += 1
                required = SAFETY_CONFIG["low_demand_readings_for_scale_down"]

                if state["low_demand_count"] >= required:
                    if len(before_active_nodes) <= SAFETY_CONFIG["min_nodes"]:
                        action_reason = generate_action_reason(
                            "scale_down", {"trigger": "min_nodes"}
                        )
                        state["current_action_reason"] = action_reason
                        log_blocked_scaling_action(
                            state,
                            "scale_down",
                            action_reason,
                            block_type="Safety Limit",
                        )
                        scale_action = "Scale Down Blocked"
                        scale_explanation = action_reason
                        transaction_status = "Safety Block"
                    else:
                        action_reason = generate_action_reason(
                            "scale_down",
                            {
                                "trigger": "scale_down",
                                "low_demand_readings": required,
                                "capacity_threshold_percent": 35.0,
                            },
                        )
                        success, message, status = _attempt_guarded_scale(
                            state,
                            action="scale_down",
                            action_reason=action_reason,
                            validation_request_rate=actual_request_rate,
                        )
                        if success:
                            state["low_demand_count"] = 0
                        scale_action = (
                            "Scale Down" if success else "Scale Down Blocked"
                        )
                        scale_explanation = message
                        transaction_status = status
                else:
                    action_reason = generate_action_reason(
                        "maintain",
                        {
                            "trigger": "low_demand_observing",
                            "low_demand_count": state["low_demand_count"],
                            "required": required,
                        },
                    )
                    state["current_action_reason"] = action_reason
                    scale_action = "Monitoring for Scale Down"
                    scale_explanation = action_reason
                    transaction_status = "Observing"
            else:
                state["low_demand_count"] = 0
                action_reason = generate_action_reason(
                    "maintain", {"trigger": "maintain"}
                )
                state["current_action_reason"] = action_reason
                scale_explanation = action_reason

    post_nodes, after_avg_cpu, after_avg_memory = distribute_workload(
        state["cluster_nodes"], control_request_rate
    )
    state["cluster_nodes"] = post_nodes
    active_post_nodes = [
        node for node in post_nodes if node["status"] != "Offline"
    ]
    after_capacity = sum(node["capacity"] for node in active_post_nodes)

    persist_recovery_state(state)
    return {
        "pre_nodes": pre_nodes,
        "post_nodes": post_nodes,
        "before_active_nodes": before_active_nodes,
        "active_post_nodes": active_post_nodes,
        "before_avg_cpu": before_avg_cpu,
        "before_avg_memory": before_avg_memory,
        "after_avg_cpu": after_avg_cpu,
        "after_avg_memory": after_avg_memory,
        "before_capacity": before_capacity,
        "after_capacity": after_capacity,
        "control_request_rate": control_request_rate,
        "predictive_ops_enabled": predictive_allowed,
        "autonomy_level": state.get("autonomy_level", "SAFE_MODE"),
        "scale_action": scale_action,
        "scale_explanation": scale_explanation,
        "action_reason": state["current_action_reason"],
        "transaction_status": transaction_status,
    }


def append_history(
    state: MutableMapping[str, Any], current_reading: dict[str, Any]
) -> None:
    """Append one reading while keeping the configured history limit."""
    state["history"].append(current_reading)
    state["history"] = state["history"][-HISTORY_LIMIT:]
