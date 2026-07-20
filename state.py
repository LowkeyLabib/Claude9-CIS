"""Streamlit session-state initialization and guarded scaling orchestration."""

import copy
from pathlib import Path
from typing import Any, MutableMapping

import streamlit as st

from cluster import (
    apply_scaling_action,
    cooldown_remaining,
    distribute_workload,
    validate_cluster,
)
from config import HISTORY_LIMIT, RECOVERY_FILE, SAFETY_CONFIG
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
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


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
    predicted_request_rate: float,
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
        proposed_nodes, predicted_request_rate
    )
    valid, validation_reasons = validate_cluster(
        proposed_nodes, predicted_request_rate
    )

    if valid:
        state["cluster_nodes"] = proposed_nodes
        state["last_committed_nodes"] = copy.deepcopy(proposed_nodes)
        state["last_scale_time"] = utc_timestamp()
        state["pending_transaction"]["status"] = "Committed"
        state["consecutive_validation_failures"] = 0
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


def run_guarded_autoscaling(
    state: MutableMapping[str, Any],
    predicted_request_rate: float,
    risk_level: str,
    anomaly_detected: bool,
) -> dict[str, Any]:
    """Evaluate demand and execute guarded cluster scaling when permitted."""
    pre_nodes, before_avg_cpu, before_avg_memory = distribute_workload(
        state["cluster_nodes"], predicted_request_rate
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
    scale_up_cooldown = cooldown_remaining(state, "scale_up")

    if failed_nodes and state["autoscaling_enabled"] and not anomaly_detected:
        if scale_up_cooldown <= 0:
            success, message = run_scaling_transaction(
                state,
                "replace_failed",
                "A node heartbeat failed and replacement capacity is required.",
                predicted_request_rate,
            )
            scale_action = "Replace Failed Node"
            scale_explanation = message
            transaction_status = "Committed" if success else "Rolled Back"
        else:
            scale_action = "Failure Detected — Cooldown Active"
            scale_explanation = (
                f"Replacement delayed for {scale_up_cooldown:.0f}s by safety cooldown."
            )
            transaction_status = "Blocked"

    elif anomaly_detected:
        scale_action = "Autoscaling Paused"
        scale_explanation = (
            "Anomaly investigation is prioritized before changing capacity."
        )
        transaction_status = "Safety Block"

    elif not state["autoscaling_enabled"]:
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
            state["low_demand_count"] = 0
            if len(pre_nodes) >= SAFETY_CONFIG["max_nodes"]:
                scale_action = "Scale Up Blocked"
                scale_explanation = (
                    "Maximum node limit reached. Operator review required."
                )
                transaction_status = "Safety Block"
            elif scale_up_cooldown > 0:
                scale_action = "Scale Up Pending"
                scale_explanation = (
                    f"Safety cooldown active for {scale_up_cooldown:.0f}s."
                )
                transaction_status = "Cooldown"
            else:
                success, message = run_scaling_transaction(
                    state,
                    "scale_up",
                    "Predicted demand or utilization exceeded the safe threshold.",
                    predicted_request_rate,
                )
                scale_action = "Scale Up"
                scale_explanation = message
                transaction_status = "Committed" if success else "Rolled Back"

        elif low_demand:
            state["low_demand_count"] += 1
            required = SAFETY_CONFIG["low_demand_readings_for_scale_down"]
            if state["low_demand_count"] >= required:
                # Preserve the original application behavior: all scaling
                # transactions share the same cooldown clock.
                if scale_up_cooldown > 0:
                    scale_action = "Scale Down Pending"
                    scale_explanation = (
                        f"Safety cooldown active for {scale_up_cooldown:.0f}s."
                    )
                    transaction_status = "Cooldown"
                else:
                    success, message = run_scaling_transaction(
                        state,
                        "scale_down",
                        "Demand remained low for the configured observation window.",
                        predicted_request_rate,
                    )
                    state["low_demand_count"] = 0
                    scale_action = "Scale Down"
                    scale_explanation = message
                    transaction_status = "Committed" if success else "Rolled Back"
            else:
                scale_action = "Monitoring for Scale Down"
                scale_explanation = (
                    f"Low-demand reading {state['low_demand_count']}/{required}."
                )
                transaction_status = "Observing"
        else:
            state["low_demand_count"] = 0

    post_nodes, after_avg_cpu, after_avg_memory = distribute_workload(
        state["cluster_nodes"], predicted_request_rate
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
        "scale_action": scale_action,
        "scale_explanation": scale_explanation,
        "transaction_status": transaction_status,
    }


def append_history(
    state: MutableMapping[str, Any], current_reading: dict[str, Any]
) -> None:
    """Append one reading while keeping the configured history limit."""
    state["history"].append(current_reading)
    state["history"] = state["history"][-HISTORY_LIMIT:]
