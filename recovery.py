"""Persistent recovery state, snapshots, and rollback operations."""

import copy
import json
from pathlib import Path
from typing import Any, MutableMapping

from cluster import default_cluster_nodes, sanitize_node
from config import FORECAST_GUARD_CONFIG, HISTORY_LIMIT, RECOVERY_FILE, SAFETY_CONFIG
from utils import add_system_log, display_time, utc_timestamp


def default_recovery_payload() -> dict[str, Any]:
    """Build a valid recovery payload when no usable file exists."""
    nodes = default_cluster_nodes()
    return {
        "version": 3,
        "saved_at": utc_timestamp(),
        "cluster_nodes": nodes,
        "last_committed_nodes": copy.deepcopy(nodes),
        "snapshots": [],
        "system_logs": [],
        "last_scale_time": 0.0,
        "low_demand_count": 0,
        # Forecast Scorecard & Scaling Guard state.
        "forecast_history": [],
        "forecast_total_scored": 0,
        "forecast_trust_status": "UNVERIFIED",
        "autonomy_level": "SAFE_MODE",
        "predictive_ops_enabled": False,
        "blocked_scaling_actions": [],
        "last_scale_action": None,
        "last_scale_action_time": 0.0,
        "current_action_reason": "No scaling advice has been produced yet.",
    }


def load_recovery_state(
    recovery_file: Path = RECOVERY_FILE,
) -> tuple[dict[str, Any], str | None]:
    """Load and validate persistent recovery state.

    Version-1 recovery files remain valid. Missing challenge fields are filled
    with safe defaults and re-evaluated by the Forecast Trust Gate at startup.
    """
    if not recovery_file.exists():
        return default_recovery_payload(), None

    try:
        payload = json.loads(recovery_file.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("Recovery payload must be a JSON object.")

        nodes = [sanitize_node(node) for node in payload.get("cluster_nodes", [])]
        committed = [
            sanitize_node(node)
            for node in payload.get("last_committed_nodes", nodes)
        ]

        if not (
            SAFETY_CONFIG["min_nodes"]
            <= len(nodes)
            <= SAFETY_CONFIG["max_nodes"]
        ):
            raise ValueError("Recovered node count violates safety limits.")

        payload["cluster_nodes"] = nodes
        payload["last_committed_nodes"] = committed or copy.deepcopy(nodes)
        payload["snapshots"] = payload.get("snapshots", [])[ 
            -SAFETY_CONFIG["max_snapshot_history"] :
        ]
        payload["system_logs"] = payload.get("system_logs", [])[ 
            -SAFETY_CONFIG["max_log_entries"] :
        ]
        payload["last_scale_time"] = float(payload.get("last_scale_time", 0.0))
        payload["low_demand_count"] = int(payload.get("low_demand_count", 0))

        forecast_history = payload.get("forecast_history", [])
        if not isinstance(forecast_history, list):
            forecast_history = []
        payload["forecast_history"] = forecast_history[-HISTORY_LIMIT:]
        payload["forecast_total_scored"] = max(
            int(payload.get("forecast_total_scored", len(forecast_history))),
            len(forecast_history),
        )

        trust_status = str(payload.get("forecast_trust_status", "UNVERIFIED"))
        if trust_status not in {"UNVERIFIED", "TRUSTED", "DEGRADED"}:
            trust_status = "UNVERIFIED"
        payload["forecast_trust_status"] = trust_status

        autonomy_level = str(payload.get("autonomy_level", "SAFE_MODE"))
        if autonomy_level not in {"SAFE_MODE", "ASSISTED_MODE", "AUTONOMOUS_MODE"}:
            autonomy_level = "SAFE_MODE"
        payload["autonomy_level"] = autonomy_level
        payload["predictive_ops_enabled"] = bool(
            payload.get("predictive_ops_enabled", False)
        )

        blocked = payload.get("blocked_scaling_actions", [])
        if not isinstance(blocked, list):
            blocked = []
        payload["blocked_scaling_actions"] = blocked[
            -int(FORECAST_GUARD_CONFIG["max_blocked_actions"]) :
        ]

        last_action = payload.get("last_scale_action")
        if last_action not in {"scale_up", "scale_down", None}:
            last_action = None
        payload["last_scale_action"] = last_action
        payload["last_scale_action_time"] = float(
            payload.get("last_scale_action_time", 0.0)
        )
        payload["current_action_reason"] = str(
            payload.get(
                "current_action_reason",
                "No scaling advice has been produced yet.",
            )
        )

        # A pending forecast is intentionally not restored: a process restart
        # breaks the strict "next reading" continuity required for fair scoring.
        payload["pending_forecast"] = None
        return payload, "Recovery state restored from disk."
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return (
            default_recovery_payload(),
            f"Recovery file was invalid and safely ignored: {exc}",
        )


def persist_recovery_state(
    state: MutableMapping[str, Any], recovery_file: Path = RECOVERY_FILE
) -> None:
    """Atomically persist the last stable application and challenge state."""
    payload = {
        "version": 3,
        "saved_at": utc_timestamp(),
        "cluster_nodes": state["cluster_nodes"],
        "last_committed_nodes": state["last_committed_nodes"],
        "snapshots": state["cluster_snapshots"][
            -SAFETY_CONFIG["max_snapshot_history"] :
        ],
        "system_logs": state["system_logs"][
            -SAFETY_CONFIG["max_log_entries"] :
        ],
        "last_scale_time": state["last_scale_time"],
        "low_demand_count": state["low_demand_count"],
        "forecast_history": state.get("forecast_history", [])[-HISTORY_LIMIT:],
        "forecast_total_scored": int(state.get("forecast_total_scored", 0)),
        "forecast_trust_status": state.get("forecast_trust_status", "UNVERIFIED"),
        "autonomy_level": state.get("autonomy_level", "SAFE_MODE"),
        "predictive_ops_enabled": bool(state.get("predictive_ops_enabled", False)),
        "blocked_scaling_actions": state.get("blocked_scaling_actions", [])[ 
            -int(FORECAST_GUARD_CONFIG["max_blocked_actions"]) :
        ],
        "last_scale_action": state.get("last_scale_action"),
        "last_scale_action_time": float(state.get("last_scale_action_time", 0.0)),
        "current_action_reason": state.get(
            "current_action_reason",
            "No scaling advice has been produced yet.",
        ),
    }

    temporary = recovery_file.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(recovery_file)
        state["persistence_error"] = ""
    except OSError as exc:
        state["persistence_error"] = str(exc)


def create_snapshot(
    state: MutableMapping[str, Any], reason: str, action: str
) -> dict[str, Any]:
    """Create a bounded in-memory snapshot before a cluster mutation."""
    snapshot = {
        "id": f"snapshot-{int(utc_timestamp() * 1000)}",
        "timestamp": utc_timestamp(),
        "time": display_time(),
        "reason": reason,
        "action": action,
        "nodes": copy.deepcopy(state["cluster_nodes"]),
        "last_scale_time": state["last_scale_time"],
        "low_demand_count": state["low_demand_count"],
    }
    state["cluster_snapshots"].append(snapshot)
    state["cluster_snapshots"] = state["cluster_snapshots"][
        -SAFETY_CONFIG["max_snapshot_history"] :
    ]
    return snapshot


def restore_snapshot(
    state: MutableMapping[str, Any],
    snapshot: dict[str, Any],
    initiator: str = "System",
    reason: str = "Rollback requested",
) -> tuple[bool, str]:
    """Validate and restore a previous cluster snapshot."""
    try:
        restored_nodes = [sanitize_node(node) for node in snapshot["nodes"]]
        if not (
            SAFETY_CONFIG["min_nodes"]
            <= len(restored_nodes)
            <= SAFETY_CONFIG["max_nodes"]
        ):
            raise ValueError("Snapshot violates node-count safety limits.")

        state["cluster_nodes"] = restored_nodes
        state["last_committed_nodes"] = copy.deepcopy(restored_nodes)
        state["last_scale_time"] = float(snapshot.get("last_scale_time", 0.0))
        state["low_demand_count"] = int(snapshot.get("low_demand_count", 0))
        state["pending_transaction"] = None
        state["consecutive_validation_failures"] = 0
        add_system_log(state, reason, initiator=initiator, result="Rollback")
        persist_recovery_state(state)
        return True, "Previous committed cluster state restored."
    except (KeyError, TypeError, ValueError) as exc:
        add_system_log(
            state,
            f"Rollback failed: {exc}",
            initiator=initiator,
            result="Failed",
        )
        return False, str(exc)
