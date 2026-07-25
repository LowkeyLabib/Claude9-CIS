"""Cluster nodes, health checks, workload distribution, and scaling primitives."""

import copy
from typing import Any, MutableMapping

import numpy as np

from config import SAFETY_CONFIG
from utils import add_system_log, utc_timestamp


def make_node(index: int, status: str = "Healthy") -> dict[str, Any]:
    """Create a node using the application's canonical node schema."""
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


def default_cluster_nodes() -> list[dict[str, Any]]:
    """Return the default three-node cluster."""
    return [make_node(index) for index in range(1, 4)]


def sanitize_node(node: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a node loaded from persistent storage."""
    safe = make_node(1)
    if isinstance(node, dict):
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


def classify_node_status(cpu: float, memory: float, heartbeat_age: float) -> str:
    """Classify node status from utilization and heartbeat freshness."""
    if heartbeat_age > SAFETY_CONFIG["heartbeat_timeout_seconds"]:
        return "Offline"
    if cpu >= 90 or memory >= 90:
        return "Overloaded"
    if cpu >= 70 or memory >= 70:
        return "Moderate"
    return "Healthy"


def calculate_health_score(cpu: float, memory: float, status: str) -> float:
    """Calculate a normalized node health score."""
    if status == "Offline":
        return 0.0
    score = 100.0 - (cpu * 0.55 + memory * 0.35)
    if status == "Overloaded":
        score -= 10
    return round(float(np.clip(score, 0, 100)), 2)


def refresh_heartbeats(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Refresh heartbeats for all nodes that are not offline."""
    now = utc_timestamp()
    refreshed: list[dict[str, Any]] = []
    for node in nodes:
        current = dict(node)
        if current.get("status") != "Offline":
            current["last_heartbeat"] = now
        refreshed.append(current)
    return refreshed


def distribute_workload(
    nodes: list[dict[str, Any]], total_requests: float
) -> tuple[list[dict[str, Any]], float, float]:
    """Distribute requests using bounded CPU/memory-aware balancing weights."""
    distributed = [sanitize_node(node) for node in nodes]
    if not distributed:
        return [], 0.0, 0.0

    now = utc_timestamp()
    active_nodes: list[dict[str, Any]] = []
    for node in distributed:
        heartbeat_age = now - float(node.get("last_heartbeat", now))
        if (
            node.get("status") == "Offline"
            or heartbeat_age > SAFETY_CONFIG["heartbeat_timeout_seconds"]
        ):
            node["status"] = "Offline"
            node["assigned_requests"] = 0.0
            node["cpu"] = 0.0
            node["memory"] = 0.0
            node["health_score"] = 0.0
        else:
            active_nodes.append(node)

    if not active_nodes:
        return distributed, 0.0, 0.0

    # Use CPU/memory headroom as a balancing signal, but bound how much any
    # single node can dominate. Without this bound, a freshly provisioned node
    # (0% CPU/memory) can receive nearly the entire workload while older nodes
    # are busy, causing the post-scaling validation to fail immediately.
    raw_scores: list[float] = []
    for node in active_nodes:
        score = (
            max(5.0, 100.0 - float(node.get("cpu", 0))) * 0.6
            + max(5.0, 100.0 - float(node.get("memory", 0))) * 0.4
        )
        raw_scores.append(score)

    mean_score = float(np.mean(raw_scores)) if raw_scores else 1.0
    bounded_weights = [
        float(np.clip(score / max(mean_score, 1.0), 0.85, 1.15))
        for score in raw_scores
    ]
    total_weight = sum(bounded_weights) or float(len(active_nodes))

    for node, weight in zip(active_nodes, bounded_weights):
        assigned = total_requests * (weight / total_weight)
        utilization = assigned / max(float(node["capacity"]), 1.0)
        node["assigned_requests"] = round(assigned, 2)
        node["cpu"] = round(min(100.0, 18 + utilization * 82), 2)
        node["memory"] = round(min(100.0, 28 + utilization * 68), 2)
        heartbeat_age = now - float(node["last_heartbeat"])
        node["status"] = classify_node_status(
            node["cpu"], node["memory"], heartbeat_age
        )
        node["health_score"] = calculate_health_score(
            node["cpu"], node["memory"], node["status"]
        )

    available = [node for node in distributed if node["status"] != "Offline"]
    avg_cpu = float(np.mean([node["cpu"] for node in available])) if available else 0.0
    avg_memory = (
        float(np.mean([node["memory"] for node in available])) if available else 0.0
    )
    return distributed, avg_cpu, avg_memory


def validate_cluster(
    nodes: list[dict[str, Any]], predicted_request_rate: float
) -> tuple[bool, list[str]]:
    """Validate a proposed cluster state before committing it."""
    if not nodes:
        return False, ["No cluster nodes are available."]

    reasons: list[str] = []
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


def next_node_index(nodes: list[dict[str, Any]]) -> int:
    """Choose the next numeric node identifier without reusing active names."""
    indexes: list[int] = []
    for node in nodes:
        suffix = str(node.get("name", "")).split()[-1]
        if suffix.isdigit():
            indexes.append(int(suffix))
    return max(indexes or [len(nodes)]) + 1


def apply_scaling_action(
    nodes: list[dict[str, Any]], action: str
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Apply a requested scaling mutation to a copy of the cluster."""
    updated = copy.deepcopy(nodes)

    if action == "scale_up":
        if len(updated) >= SAFETY_CONFIG["max_nodes"]:
            return None, "Maximum node limit reached."
        new_node = make_node(next_node_index(updated), status="Provisioning")
        new_node["status"] = "Healthy"
        new_node["last_heartbeat"] = utc_timestamp()
        updated.append(new_node)

    elif action == "scale_down":
        active_nodes = [node for node in updated if node["status"] != "Offline"]
        if len(active_nodes) <= SAFETY_CONFIG["min_nodes"]:
            return None, "Minimum node limit reached."
        removable = min(
            active_nodes,
            key=lambda node: (node["assigned_requests"], node["cpu"]),
        )
        updated = [node for node in updated if node["name"] != removable["name"]]

    elif action == "replace_failed":
        if len(updated) >= SAFETY_CONFIG["max_nodes"]:
            return None, "Maximum node limit prevents replacement."
        updated.append(make_node(next_node_index(updated), status="Healthy"))

    else:
        return None, f"Unsupported scaling action: {action}"

    return updated, None


def cooldown_remaining(
    state: MutableMapping[str, Any], action: str = "scale_up"
) -> float:
    """Return the action-specific scaling cooldown remaining in seconds."""
    cooldown_key = (
        "scale_down_cooldown_seconds"
        if action == "scale_down"
        else "scale_up_cooldown_seconds"
    )
    elapsed = utc_timestamp() - float(state["last_scale_time"])
    return max(0.0, SAFETY_CONFIG[cooldown_key] - elapsed)


def apply_pending_node_failure(state: MutableMapping[str, Any]) -> None:
    """Apply a queued node-failure simulation exactly once."""
    if not state["simulate_node_failure"]:
        return

    candidates = [
        node for node in state["cluster_nodes"] if node["status"] != "Offline"
    ]
    if candidates:
        failed = max(
            candidates,
            key=lambda node: node.get("assigned_requests", 0.0),
        )
        failed["status"] = "Offline"
        failed["last_heartbeat"] = (
            utc_timestamp() - SAFETY_CONFIG["heartbeat_timeout_seconds"] - 1
        )
        failed["assigned_requests"] = 0.0
        add_system_log(
            state,
            f"{failed['name']} heartbeat lost and node marked Offline.",
            result="Failure",
        )
    state["simulate_node_failure"] = False
