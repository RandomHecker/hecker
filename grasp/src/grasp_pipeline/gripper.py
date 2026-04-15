#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import time
from pathlib import Path

try:
    import rospy
except ImportError:
    rospy = None


class NoopGripper:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def activate(self) -> None:
        return

    def open(self) -> None:
        return

    def close(self) -> None:
        return


class Robotiq2FTopicGripper:
    def __init__(self, cfg: dict):
        if rospy is None:
            raise RuntimeError("目前環境沒有 rospy，無法控制 2F-85 topic")
        from robotiq_2f_gripper_control.msg import Robotiq2FGripper_robot_output

        ros_log_dir = Path(__file__).resolve().parents[2] / "logs" / "roslog"
        ros_log_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("ROS_LOG_DIR", str(ros_log_dir))
        if not rospy.core.is_initialized():
            rospy.init_node("grasp_gripper_node", anonymous=True, disable_signals=True)
        self.msg_type = Robotiq2FGripper_robot_output
        self.cfg = cfg
        self.pub = rospy.Publisher(cfg["topic_2f"], self.msg_type, queue_size=10)
        time.sleep(0.3)

    def _publish(self, position: int) -> None:
        msg = self.msg_type()
        msg.rACT = 1
        msg.rGTO = 1
        msg.rATR = 0
        msg.rPR = int(position)
        msg.rSP = int(self.cfg["speed_value"])
        msg.rFR = int(self.cfg["force_value"])
        self.pub.publish(msg)

    def activate(self) -> None:
        self._publish(self.cfg["open_value"])
        time.sleep(0.5)

    def open(self) -> None:
        self._publish(self.cfg["open_value"])
        time.sleep(float(self.cfg["open_wait_s"]))

    def close(self) -> None:
        self._publish(self.cfg["close_value"])
        time.sleep(float(self.cfg["close_wait_s"]))


class Robotiq85MsgGripper:
    def __init__(self, cfg: dict):
        if rospy is None:
            raise RuntimeError("目前環境沒有 rospy，無法控制 robotiq_85_msgs")
        from robotiq_85_msgs.msg import GripperCmd

        ros_log_dir = Path(__file__).resolve().parents[2] / "logs" / "roslog"
        ros_log_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("ROS_LOG_DIR", str(ros_log_dir))
        if not rospy.core.is_initialized():
            rospy.init_node("grasp_gripper_node", anonymous=True, disable_signals=True)
        self.msg_type = GripperCmd
        self.cfg = cfg
        self.pub = rospy.Publisher(cfg["topic_85"], self.msg_type, queue_size=10)
        time.sleep(0.3)

    def _publish(self, position_m: float) -> None:
        msg = self.msg_type()
        msg.emergency_release = False
        msg.emergency_release_dir = 0
        msg.stop = False
        msg.position = float(position_m)
        msg.speed = float(self.cfg["robotiq_85_speed_mps"])
        msg.force = float(self.cfg["robotiq_85_force_n"])
        self.pub.publish(msg)

    def activate(self) -> None:
        return

    def open(self) -> None:
        self._publish(float(self.cfg["robotiq_85_open_m"]))
        time.sleep(float(self.cfg["open_wait_s"]))

    def close(self) -> None:
        self._publish(float(self.cfg["robotiq_85_close_m"]))
        time.sleep(float(self.cfg["close_wait_s"]))


def build_gripper(cfg: dict):
    if cfg["system"]["dry_run"]:
        return NoopGripper(cfg["gripper"])
    backend = cfg["gripper"]["backend"]
    if backend == "none":
        return NoopGripper(cfg["gripper"])
    if backend == "robotiq_2f_topic":
        return Robotiq2FTopicGripper(cfg["gripper"])
    if backend == "robotiq_85_msg":
        return Robotiq85MsgGripper(cfg["gripper"])
    raise ValueError(f"未知夾爪後端：{backend}")
