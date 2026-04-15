#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .geometry import make_transform, quaternion_to_matrix

try:
    import rospy
    from geometry_msgs.msg import PoseStamped
except ImportError:
    rospy = None
    PoseStamped = None


@dataclass
class ToolPoseSample:
    T_base_tool: np.ndarray
    source: str
    stamp: float


def parse_pose_xyz_rpy_deg(values: Iterable[float]) -> np.ndarray:
    values = list(values)
    if len(values) != 6:
        raise ValueError("工具姿態必須提供 6 個值：x y z roll pitch yaw")
    xyz = values[:3]
    rpy_rad = [math.radians(v) for v in values[3:]]
    return make_transform(xyz, rpy_rad)


def _ensure_ros_node(node_name: str) -> None:
    if rospy is None:
        raise RuntimeError("目前環境沒有 rospy，無法從 ROS 讀取 /tool_pose")
    ros_log_dir = Path(__file__).resolve().parents[2] / "logs" / "roslog"
    ros_log_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROS_LOG_DIR", str(ros_log_dir))
    if not rospy.core.is_initialized():
        rospy.init_node(node_name, anonymous=True, disable_signals=True)


def wait_for_tool_pose_ros(topic: str, timeout_s: float = 3.0) -> ToolPoseSample:
    _ensure_ros_node("grasp_tool_pose_reader")
    lock = threading.Lock()
    state = {"msg": None}

    def callback(msg: PoseStamped) -> None:
        with lock:
            state["msg"] = msg

    sub = rospy.Subscriber(topic, PoseStamped, callback, queue_size=1)
    deadline = time.time() + timeout_s
    try:
        while time.time() < deadline:
            with lock:
                msg = state["msg"]
            if msg is not None:
                quat = msg.pose.orientation
                pos = msg.pose.position
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = quaternion_to_matrix(quat.x, quat.y, quat.z, quat.w)
                T[:3, 3] = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
                stamp = msg.header.stamp.to_sec() if msg.header.stamp else time.time()
                return ToolPoseSample(T_base_tool=T, source=f"ROS:{topic}", stamp=stamp)
            time.sleep(0.03)
    finally:
        sub.unregister()
    raise TimeoutError(f"等待 {topic} 超時，尚未收到工具姿態")
