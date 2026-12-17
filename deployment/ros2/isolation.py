"""Verify local isolation before creating any ROS context."""

from __future__ import annotations

import os
import secrets
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Session:
    context: object
    namespace: str
    isolation: dict


@contextmanager
def offline_session():
    keys = ("net", "ipc", "mnt", "shm")
    current = {key: Path(f"/proc/self/ns/{key}").stat().st_ino for key in keys[:-1]}
    current["shm"] = Path("/dev/shm").stat().st_dev
    interfaces = [name for _, name in socket.if_nameindex()]
    routes = Path("/proc/net/route").read_text().splitlines()[1:]
    parent = os.environ.get("STR_OFFLINE_PARENT", "").split(",")
    domain = int(os.environ.get("ROS_DOMAIN_ID", "-1"))
    if (
        interfaces != ["lo"]
        or routes
        or len(parent) != len(keys)
        or any(str(current[key]) == previous for key, previous in zip(keys, parent))
        or not 10 <= domain <= 98
        or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
        or os.environ.get("ROS_DISTRO") != "humble"
        or os.environ.get("RMW_IMPLEMENTATION") != "rmw_fastrtps_cpp"
    ):
        raise RuntimeError("Require scripts/ros2_offline.sh with private loopback, IPC and /dev/shm")

    import rclpy

    context = rclpy.Context()
    rclpy.init(args=[], context=context, domain_id=domain)
    try:
        isolation = {
            "domain": context.get_domain_id(),
            "distro": os.environ["ROS_DISTRO"],
            "rclpy": rclpy.__file__,
            "localhost_only": os.environ["ROS_LOCALHOST_ONLY"] == "1",
            "routes": routes,
            "rmw": rclpy.get_rmw_implementation_identifier(),
            "interfaces": interfaces,
            "parent": dict(zip(keys, map(int, parent), strict=True)),
            "current": current,
            "pid": os.getpid(),
        }
        yield Session(context, "/simtoolreal_offline_" + secrets.token_hex(8), isolation)
    finally:
        context.try_shutdown()


def verify_graph(node, endpoints):
    """Verify resolved topic types and peer names before publishing the first sample."""
    ns = node.get_namespace()
    expected_nodes = {(name, ns) for _, pub, subs in endpoints.values() for name in (pub, *subs)}
    nodes = node.get_node_names_and_namespaces()
    if len(nodes) != len(expected_nodes) or set(nodes) != expected_nodes:
        raise RuntimeError(f"Unexpected ROS 2 nodes {nodes}")

    def peers(infos):
        return sorted(f"{info.node_namespace}/{info.node_name}" for info in infos)

    expected_topics = {}
    for name, (kind, pub, subs) in endpoints.items():
        expected_topics[f"{ns}/{name}"] = {
            "type": kind,
            "publishers": [f"{ns}/{pub}"],
            "subscriptions": sorted(f"{ns}/{sub}" for sub in subs),
        }
    topics = {}
    for topic, types in node.get_topic_names_and_types():
        if topic in ("/parameter_events", "/rosout"):
            continue
        topics[topic] = {
            "type": types[0] if len(types) == 1 else types,
            "publishers": peers(node.get_publishers_info_by_topic(topic)),
            "subscriptions": peers(node.get_subscriptions_info_by_topic(topic)),
        }
    if topics != expected_topics:
        raise RuntimeError(f"Unexpected ROS 2 topics or peers {topics}")
    return {"nodes": sorted(name for name, _ in nodes), "topics": topics}
