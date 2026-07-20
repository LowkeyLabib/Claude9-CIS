"""Synthetic workload and metric generation for the live demo."""

import random
from typing import Any, MutableMapping


def simulate_workload(state: MutableMapping[str, Any]) -> dict[str, float | int]:
    """Advance the synthetic workload by one live dashboard cycle."""
    state["active_users"] += random.randint(-20, 60)
    state["active_users"] = max(state["active_users"], 50)
    active_users = int(state["active_users"])

    expected_request_rate = active_users * 2.0
    expected_cpu_usage = 20 + active_users * 0.008
    expected_memory_usage = 30 + active_users * 0.005
    expected_response_time = 0.3 + active_users * 0.0004

    request_rate = int(active_users * random.uniform(1.5, 2.5))
    cpu_usage = min(100.0, expected_cpu_usage + random.uniform(-4, 4))
    memory_usage = min(100.0, expected_memory_usage + random.uniform(-3, 3))
    response_time = max(
        0.1,
        expected_response_time + random.uniform(-0.1, 0.1),
    )

    if state["inject_anomaly"]:
        cpu_usage = min(100.0, cpu_usage + random.uniform(30, 45))
        memory_usage = min(100.0, memory_usage + random.uniform(20, 35))
        response_time += random.uniform(2.0, 4.0)
        state["inject_anomaly"] = False

    return {
        "active_users": active_users,
        "expected_request_rate": expected_request_rate,
        "expected_cpu_usage": expected_cpu_usage,
        "expected_memory_usage": expected_memory_usage,
        "expected_response_time": expected_response_time,
        "request_rate": request_rate,
        "cpu_usage": cpu_usage,
        "memory_usage": memory_usage,
        "response_time": response_time,
    }
