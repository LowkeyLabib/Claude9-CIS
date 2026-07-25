"""Central configuration for the Claude9 Cluster Intelligence System."""

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
RECOVERY_FILE = APP_DIR / "recovery_state.json"

PAGE_CONFIG = {
    "page_title": "Claude9 Cluster Monitor",
    "page_icon": "🛡️",
    "layout": "wide",
}

APP_TITLE = "Claude9 Cluster Intelligence System"
APP_CAPTION = (
    "AI-assisted workload prediction, forecast verification, guarded autoscaling, "
    "fault recovery, transactional rollback, and persistent recovery state."
)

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

# Forecast Scorecard & Scaling Guard challenge policy.
FORECAST_GUARD_CONFIG = {
    "min_verified_forecasts": 5,
    # Accuracy bands used to decide how much autonomous authority the
    # forecasting model receives after the initial five verifications.
    "assisted_mode_threshold": 75.0,
    "trust_threshold": 85.0,
    "rolling_window": 20,
    "scaling_guard_cooldown_seconds": 20,
    "max_blocked_actions": 100,
}

HISTORY_LIMIT = 120
ANOMALY_BASELINE_READINGS = 20
ANOMALY_TRAINING_WINDOW = 50
REFRESH_SECONDS = 1
AUTO_REFRESH_ENABLED = os.getenv("CLAUDE9_DISABLE_AUTO_REFRESH", "0") != "1"
