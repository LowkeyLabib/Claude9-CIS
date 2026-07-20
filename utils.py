"""Small shared helpers used across the Claude9 application."""

import time
from datetime import datetime
from typing import Any, MutableMapping

from config import SAFETY_CONFIG


def utc_timestamp() -> float:
    """Return the current Unix timestamp."""
    return time.time()


def display_time(timestamp: float | None = None) -> str:
    """Format a Unix timestamp for the dashboard and audit log."""
    value = timestamp if timestamp is not None else utc_timestamp()
    return datetime.fromtimestamp(value).strftime("%H:%M:%S")


def add_system_log(
    state: MutableMapping[str, Any],
    message: str,
    initiator: str = "System",
    result: str = "Info",
) -> None:
    """Append a bounded audit-log entry to application state."""
    entry = {
        "time": display_time(),
        "timestamp": utc_timestamp(),
        "initiator": initiator,
        "result": result,
        "message": message,
    }
    state["system_logs"].append(entry)
    state["system_logs"] = state["system_logs"][-SAFETY_CONFIG["max_log_entries"] :]
