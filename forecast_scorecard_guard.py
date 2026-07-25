"""Forecast Scorecard & Scaling Guard for Claude9.

This module adds four challenge-facing capabilities without replacing Claude9's
existing prediction, anomaly, cluster, or transactional recovery layers:

- Forecast Scorecard: every prediction is compared with the next actual reading.
- Forecast Trust Gate: the first five forecasts are verification-only.
- Action Reasoning: every scaling decision has one primary human-readable reason.
- Scaling Guard: rapid scale-up/down attempts are blocked and logged.

Locked policy:
- Predictive operations are verification-only for the first five completed checks.
- After forecast #5, measured accuracy selects an autonomy level:
  SAFE_MODE (<75%), ASSISTED_MODE (75%-<85%), or AUTONOMOUS_MODE (>=85%).
- Only AUTONOMOUS_MODE allows forecast-driven scaling to execute automatically.
- ASSISTED_MODE keeps forecasts active as recommendations while actual-metric
  reactive scaling remains autonomous.
- Forecasts continue to be scored continuously, so autonomy can move between
  modes as rolling performance changes.
"""

from __future__ import annotations

import math
from typing import Any, MutableMapping

from config import FORECAST_GUARD_CONFIG, HISTORY_LIMIT
from utils import add_system_log, display_time, utc_timestamp


MIN_VERIFIED_FORECASTS = int(FORECAST_GUARD_CONFIG["min_verified_forecasts"])
ASSISTED_MODE_THRESHOLD = float(FORECAST_GUARD_CONFIG["assisted_mode_threshold"])
FORECAST_TRUST_THRESHOLD = float(FORECAST_GUARD_CONFIG["trust_threshold"])
FORECAST_ROLLING_WINDOW = int(FORECAST_GUARD_CONFIG["rolling_window"])
SCALING_GUARD_COOLDOWN_SECONDS = float(
    FORECAST_GUARD_CONFIG["scaling_guard_cooldown_seconds"]
)
MAX_BLOCKED_ACTIONS = int(FORECAST_GUARD_CONFIG["max_blocked_actions"])


def initialize_forecast_guard_state(
    state: MutableMapping[str, Any],
) -> None:
    """Initialize scorecard, trust-gate, reasoning, and scaling-guard state."""
    defaults: dict[str, Any] = {
        "pending_forecast": None,
        "forecast_history": [],
        "forecast_total_scored": 0,
        "forecast_trust_status": "UNVERIFIED",
        "autonomy_level": "SAFE_MODE",
        # Retained for compatibility with the existing state/dashboard flow.
        # True only in AUTONOMOUS_MODE.
        "predictive_ops_enabled": False,
        "blocked_scaling_actions": [],
        "last_scale_action": None,
        "last_scale_action_time": 0.0,
        "current_action_reason": "No scaling advice has been produced yet.",
    }

    for key, value in defaults.items():
        if key not in state:
            state[key] = value


def calculate_forecast_accuracy(
    predicted_value: float,
    actual_value: float,
) -> dict[str, float]:
    """Calculate absolute error, percentage error, and simple accuracy."""
    predicted = float(predicted_value)
    actual = float(actual_value)

    if not math.isfinite(predicted) or not math.isfinite(actual):
        raise ValueError("Forecast values must be finite numbers.")
    if predicted < 0 or actual < 0:
        raise ValueError("Forecast and actual request rates cannot be negative.")

    absolute_error = abs(predicted - actual)
    if actual == 0:
        percentage_error = 0.0 if predicted == 0 else 100.0
    else:
        percentage_error = (absolute_error / actual) * 100.0

    accuracy = max(0.0, min(100.0, 100.0 - percentage_error))
    return {
        "absolute_error": round(absolute_error, 2),
        "percentage_error": round(percentage_error, 2),
        "accuracy": round(accuracy, 2),
    }


def score_pending_forecast(
    state: MutableMapping[str, Any],
    actual_request_rate: float,
) -> dict[str, Any] | None:
    """Verify the previous forecast against the newly arrived actual reading."""
    pending = state.get("pending_forecast")
    if pending is None:
        return None

    predicted_value = float(pending["predicted_value"])
    metrics = calculate_forecast_accuracy(predicted_value, actual_request_rate)
    total_scored = max(
        int(state.get("forecast_total_scored", 0)),
        len(state.get("forecast_history", [])),
    ) + 1

    scorecard_entry: dict[str, Any] = {
        "forecast_number": total_scored,
        "forecast_time": pending["forecast_time"],
        "forecast_timestamp": pending["forecast_timestamp"],
        "verified_time": display_time(),
        "verified_timestamp": utc_timestamp(),
        "predicted_value": round(predicted_value, 2),
        "actual_value": round(float(actual_request_rate), 2),
        "absolute_error": metrics["absolute_error"],
        "percentage_error": metrics["percentage_error"],
        "accuracy": metrics["accuracy"],
    }

    history = list(state.get("forecast_history", []))
    history.append(scorecard_entry)
    state["forecast_history"] = history[-HISTORY_LIMIT:]
    state["forecast_total_scored"] = total_scored
    state["pending_forecast"] = None
    return scorecard_entry


def store_pending_forecast(
    state: MutableMapping[str, Any],
    predicted_request_rate: float,
) -> dict[str, Any]:
    """Store the newest prediction so the next real reading can verify it."""
    if state.get("pending_forecast") is not None:
        raise RuntimeError(
            "A forecast is already pending verification. "
            "Call score_pending_forecast() before storing the next forecast."
        )

    predicted = float(predicted_request_rate)
    if not math.isfinite(predicted):
        raise ValueError("Predicted request rate must be a finite number.")
    if predicted < 0:
        raise ValueError("Predicted request rate cannot be negative.")

    now = utc_timestamp()
    pending_forecast = {
        "forecast_time": display_time(now),
        "forecast_timestamp": now,
        "predicted_value": round(predicted, 2),
        "target": "next_request_rate",
    }
    state["pending_forecast"] = pending_forecast
    return pending_forecast


def calculate_rolling_forecast_metrics(
    state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Calculate rolling forecast accuracy and error statistics."""
    history = list(state.get("forecast_history", []))
    total_scored = max(
        int(state.get("forecast_total_scored", 0)),
        len(history),
    )

    if not history:
        return {
            "verified_forecasts": total_scored,
            "rolling_window_size": 0,
            "rolling_accuracy": None,
            "mean_absolute_error": None,
            "mean_percentage_error": None,
            "initial_verification_progress": (
                f"{min(total_scored, MIN_VERIFIED_FORECASTS)}/"
                f"{MIN_VERIFIED_FORECASTS}"
            ),
            "initial_verification_complete": (
                total_scored >= MIN_VERIFIED_FORECASTS
            ),
        }

    recent = history[-FORECAST_ROLLING_WINDOW:]
    rolling_accuracy = sum(float(item["accuracy"]) for item in recent) / len(recent)
    mean_absolute_error = sum(
        float(item["absolute_error"]) for item in recent
    ) / len(recent)
    mean_percentage_error = sum(
        float(item["percentage_error"]) for item in recent
    ) / len(recent)

    return {
        "verified_forecasts": total_scored,
        "rolling_window_size": len(recent),
        "rolling_accuracy": round(rolling_accuracy, 2),
        "mean_absolute_error": round(mean_absolute_error, 2),
        "mean_percentage_error": round(mean_percentage_error, 2),
        "initial_verification_progress": (
            f"{min(total_scored, MIN_VERIFIED_FORECASTS)}/"
            f"{MIN_VERIFIED_FORECASTS}"
        ),
        "initial_verification_complete": total_scored >= MIN_VERIFIED_FORECASTS,
    }


def evaluate_forecast_trust(
    state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Evaluate measured forecast quality and assign an autonomy level.

    The first five completed forecasts are always verification-only. After that:
    - SAFE_MODE: accuracy below 75%; forecasts are advisory only.
    - ASSISTED_MODE: 75% to below 85%; forecasts generate recommendations,
      but cannot independently execute forecast-driven scaling.
    - AUTONOMOUS_MODE: accuracy at least 85%; trusted forecasts may trigger
      predictive scaling, still subject to the Scaling Guard and transaction
      validation/rollback.

    Reactive scaling from actual metrics remains available in every mode.
    """
    metrics = calculate_rolling_forecast_metrics(state)
    verified = int(metrics["verified_forecasts"])
    rolling_accuracy = metrics["rolling_accuracy"]

    if verified < MIN_VERIFIED_FORECASTS:
        new_status = "UNVERIFIED"
        autonomy_level = "SAFE_MODE"
        predictive_enabled = False
    elif rolling_accuracy is not None and rolling_accuracy >= FORECAST_TRUST_THRESHOLD:
        new_status = "TRUSTED"
        autonomy_level = "AUTONOMOUS_MODE"
        predictive_enabled = True
    elif rolling_accuracy is not None and rolling_accuracy >= ASSISTED_MODE_THRESHOLD:
        new_status = "DEGRADED"
        autonomy_level = "ASSISTED_MODE"
        predictive_enabled = False
    else:
        new_status = "DEGRADED"
        autonomy_level = "SAFE_MODE"
        predictive_enabled = False

    previous_status = str(state.get("forecast_trust_status", "UNVERIFIED"))
    previous_autonomy = str(state.get("autonomy_level", "SAFE_MODE"))

    state["forecast_trust_status"] = new_status
    state["autonomy_level"] = autonomy_level
    state["predictive_ops_enabled"] = predictive_enabled

    if new_status != previous_status or autonomy_level != previous_autonomy:
        accuracy_text = (
            "unavailable"
            if rolling_accuracy is None
            else f"{rolling_accuracy:.2f}%"
        )

        if autonomy_level == "AUTONOMOUS_MODE":
            message = (
                f"AI autonomy changed to AUTONOMOUS_MODE after {verified} verified "
                f"forecasts with {accuracy_text} rolling accuracy. Trusted forecasts "
                "may now trigger predictive scaling."
            )
        elif autonomy_level == "ASSISTED_MODE":
            message = (
                f"AI autonomy changed to ASSISTED_MODE at {accuracy_text} rolling "
                "accuracy. Forecasts remain active as recommendations, while "
                "forecast-only scaling requires higher confidence."
            )
        elif verified < MIN_VERIFIED_FORECASTS:
            message = (
                f"AI autonomy remains SAFE_MODE during initial forecast verification "
                f"({verified}/{MIN_VERIFIED_FORECASTS}). Reactive scaling remains active."
            )
        else:
            message = (
                f"AI autonomy changed to SAFE_MODE at {accuracy_text} rolling accuracy. "
                "Forecasts remain visible and continuously scored; reactive scaling "
                "continues using actual cluster metrics."
            )

        add_system_log(
            state,
            message,
            initiator="Forecast Trust Gate",
            result=autonomy_level,
        )

    return {
        **metrics,
        "trust_status": new_status,
        "autonomy_level": autonomy_level,
        "predictive_ops_enabled": predictive_enabled,
        "assisted_mode_threshold": ASSISTED_MODE_THRESHOLD,
        "trust_threshold": FORECAST_TRUST_THRESHOLD,
        "minimum_verified_forecasts": MIN_VERIFIED_FORECASTS,
    }


def is_predictive_scaling_allowed(state: MutableMapping[str, Any]) -> bool:
    """Return True only when the model currently has autonomous authority."""
    return bool(
        state.get("predictive_ops_enabled", False)
        and state.get("forecast_trust_status") == "TRUSTED"
        and state.get("autonomy_level") == "AUTONOMOUS_MODE"
        and int(state.get("forecast_total_scored", 0)) >= MIN_VERIFIED_FORECASTS
    )


def generate_action_reason(action: str, signals: dict[str, Any]) -> str:
    """Generate one deterministic sentence naming the primary driving signal."""
    trigger = str(signals.get("trigger", "maintain"))

    if trigger == "predictive_scale_up":
        utilization = float(signals.get("predicted_capacity_percent", 0.0))
        return (
            "Scale Up because the trusted forecast predicts demand will reach "
            f"{utilization:.0f}% of available cluster capacity."
        )
    if trigger == "reactive_demand":
        utilization = float(signals.get("current_capacity_percent", 0.0))
        return (
            "Scale Up because current request demand reached "
            f"{utilization:.0f}% of available cluster capacity."
        )
    if trigger == "reactive_cpu":
        return (
            "Scale Up because current CPU utilization reached "
            f"{float(signals.get('cpu_usage', 0.0)):.0f}%."
        )
    if trigger == "reactive_memory":
        return (
            "Scale Up because current memory utilization reached "
            f"{float(signals.get('memory_usage', 0.0)):.0f}%."
        )
    if trigger == "reactive_latency":
        return (
            "Scale Up because current response time reached "
            f"{float(signals.get('response_time', 0.0)):.2f} seconds."
        )
    if trigger == "forecast_unverified":
        return (
            "Predictive Scale Up is advisory because forecast verification is still "
            f"{signals.get('verification_progress', '0/5')}; Claude9 remains in SAFE MODE."
        )
    if trigger == "forecast_assisted":
        accuracy = signals.get("rolling_accuracy")
        accuracy_text = "unavailable" if accuracy is None else f"{float(accuracy):.2f}%"
        return (
            "Predictive Scale Up is recommended but not autonomously executed because "
            f"rolling forecast accuracy is {accuracy_text}, placing Claude9 in ASSISTED MODE."
        )
    if trigger in {"forecast_safe", "forecast_degraded"}:
        accuracy = signals.get("rolling_accuracy")
        accuracy_text = "unavailable" if accuracy is None else f"{float(accuracy):.2f}%"
        return (
            "Predictive Scale Up is advisory because rolling forecast accuracy is "
            f"{accuracy_text}, below the {ASSISTED_MODE_THRESHOLD:.0f}% assisted-mode threshold; "
            "Claude9 remains in SAFE MODE."
        )
    if trigger == "scale_down":
        readings = int(signals.get("low_demand_readings", 0))
        threshold = float(signals.get("capacity_threshold_percent", 35.0))
        return (
            "Scale Down because demand remained below "
            f"{threshold:.0f}% of available capacity for {readings} consecutive readings."
        )
    if trigger == "low_demand_observing":
        count = int(signals.get("low_demand_count", 0))
        required = int(signals.get("required", 0))
        return (
            f"Maintain Capacity while low demand is verified ({count}/{required} readings)."
        )
    if trigger == "node_failure":
        node_name = str(signals.get("node_name", "A cluster node"))
        return f"Replace Failed Node because {node_name} stopped sending healthy heartbeats."
    if trigger == "anomaly":
        return (
            "Hold Scaling because Isolation Forest detected abnormal system behavior; "
            "the anomaly must be investigated before changing capacity."
        )
    if trigger == "autoscaling_disabled":
        return "Maintain Capacity because guarded autoscaling is currently disabled by the operator."
    if trigger == "max_nodes":
        return "Scale Up blocked because the configured maximum node limit has been reached."
    if trigger == "min_nodes":
        return "Scale Down blocked because the configured minimum node limit has been reached."
    if trigger == "guard_blocked":
        return str(signals.get("guard_reason", "Scaling Guard blocked the requested action."))
    if trigger == "transaction_failed":
        return (
            f"{action.replace('_', ' ').title()} could not be committed because post-change "
            "cluster validation failed and the previous state was restored."
        )
    return "Maintain Capacity because current demand and cluster health remain within safe operating limits."


def get_scaling_guard_remaining(state: MutableMapping[str, Any]) -> float:
    """Return seconds remaining in the anti-thrashing stability window."""
    last_action = state.get("last_scale_action")
    if last_action not in {"scale_up", "scale_down"}:
        return 0.0

    last_time = float(state.get("last_scale_action_time", 0.0))
    if last_time <= 0:
        return 0.0

    elapsed = utc_timestamp() - last_time
    return max(0.0, SCALING_GUARD_COOLDOWN_SECONDS - elapsed)


def check_scaling_guard(
    state: MutableMapping[str, Any],
    requested_action: str,
) -> dict[str, Any]:
    """Check whether a new automatic scale-up/down action may execute now."""
    action = str(requested_action).lower()
    if action not in {"scale_up", "scale_down"}:
        return {
            "allowed": True,
            "reason": "Scaling Guard does not apply to this action.",
            "remaining_seconds": 0.0,
            "direction_reversal": False,
        }

    remaining = get_scaling_guard_remaining(state)
    last_action = state.get("last_scale_action")
    if remaining <= 0 or last_action not in {"scale_up", "scale_down"}:
        return {
            "allowed": True,
            "reason": "Scaling Guard stability window is clear.",
            "remaining_seconds": 0.0,
            "direction_reversal": False,
        }

    reversal = action != last_action
    requested_label = "Scale Up" if action == "scale_up" else "Scale Down"
    previous_label = "Scale Up" if last_action == "scale_up" else "Scale Down"

    if reversal:
        reason = (
            f"{requested_label} blocked because direction reversal is not allowed for "
            f"another {remaining:.0f}s after the previous {previous_label} operation."
        )
    else:
        reason = (
            f"{requested_label} blocked because the Scaling Guard is active for "
            f"another {remaining:.0f}s after the previous {previous_label} operation."
        )

    return {
        "allowed": False,
        "reason": reason,
        "remaining_seconds": round(remaining, 2),
        "direction_reversal": reversal,
    }


def log_blocked_scaling_action(
    state: MutableMapping[str, Any],
    action: str,
    reason: str,
    *,
    block_type: str = "Scaling Guard",
    remaining_seconds: float = 0.0,
) -> dict[str, Any]:
    """Record every blocked scaling attempt in dedicated and system audit logs."""
    action_label = {
        "scale_up": "Scale Up",
        "scale_down": "Scale Down",
        "replace_failed": "Replace Failed Node",
    }.get(action, action.replace("_", " ").title())

    entry = {
        "time": display_time(),
        "timestamp": utc_timestamp(),
        "attempted_action": action_label,
        "result": "BLOCKED",
        "block_type": block_type,
        "reason": str(reason),
        "remaining_seconds": round(max(0.0, float(remaining_seconds)), 2),
    }

    blocked = list(state.get("blocked_scaling_actions", []))
    blocked.append(entry)
    state["blocked_scaling_actions"] = blocked[-MAX_BLOCKED_ACTIONS:]

    add_system_log(
        state,
        f"{action_label} blocked — {reason}",
        initiator=block_type,
        result="Blocked",
    )
    return entry


def record_successful_scaling_action(
    state: MutableMapping[str, Any],
    action: str,
) -> None:
    """Start/restart the stability window after a committed scale-up/down."""
    normalized = str(action).lower()
    if normalized not in {"scale_up", "scale_down"}:
        return

    now = utc_timestamp()
    state["last_scale_action"] = normalized
    state["last_scale_action_time"] = now
    if "last_scale_time" in state:
        state["last_scale_time"] = now


def get_forecast_scorecard_data(
    state: MutableMapping[str, Any],
) -> list[dict[str, Any]]:
    """Return dashboard-ready forecast verification rows."""
    rows: list[dict[str, Any]] = []
    for entry in state.get("forecast_history", []):
        rows.append(
            {
                "Forecast #": entry.get("forecast_number"),
                "Forecast Time": entry.get("forecast_time"),
                "Verified Time": entry.get("verified_time"),
                "Predicted": entry.get("predicted_value"),
                "Actual": entry.get("actual_value"),
                "Absolute Error": entry.get("absolute_error"),
                "Error %": entry.get("percentage_error"),
                "Accuracy %": entry.get("accuracy"),
            }
        )
    return rows


def get_scaling_guard_status(
    state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Return a compact dashboard summary of the anti-thrashing guard."""
    remaining = get_scaling_guard_remaining(state)
    last_action = state.get("last_scale_action")
    last_action_label = {
        "scale_up": "Scale Up",
        "scale_down": "Scale Down",
    }.get(last_action, "None")

    return {
        "active": remaining > 0,
        "status": "ACTIVE" if remaining > 0 else "CLEAR",
        "remaining_seconds": round(remaining, 2),
        "last_scale_action": last_action_label,
        "blocked_action_count": len(state.get("blocked_scaling_actions", [])),
        "cooldown_seconds": SCALING_GUARD_COOLDOWN_SECONDS,
    }


def get_forecast_guard_summary(
    state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Return one combined scorecard/trust/guard summary for the dashboard."""
    metrics = calculate_rolling_forecast_metrics(state)
    guard = get_scaling_guard_status(state)
    pending = state.get("pending_forecast")

    return {
        **metrics,
        "trust_status": state.get("forecast_trust_status", "UNVERIFIED"),
        "autonomy_level": state.get("autonomy_level", "SAFE_MODE"),
        "predictive_ops_enabled": is_predictive_scaling_allowed(state),
        "assisted_mode_threshold": ASSISTED_MODE_THRESHOLD,
        "trust_threshold": FORECAST_TRUST_THRESHOLD,
        "minimum_verified_forecasts": MIN_VERIFIED_FORECASTS,
        "pending_forecast": pending,
        "action_reason": state.get(
            "current_action_reason",
            "No scaling advice has been produced yet.",
        ),
        "scaling_guard": guard,
    }
