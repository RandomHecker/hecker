#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import List

import numpy as np

from .geometry import pose_vec_m_rad_to_mm_deg

try:
    import rospy
    from tm_msgs.srv import SetPositions, SetPositionsRequest
except ImportError:
    rospy = None
    SetPositions = None
    SetPositionsRequest = None


class DryRunMotionExecutor:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def execute_stage(self, plan, stage_name: str) -> None:
        segments = plan.approach_segments if stage_name == "approach_and_grasp" else plan.lift_segments
        for seg in segments:
            print(f"[dry-run] 略過 {seg.name}，取樣點 {len(seg.samples)}，fraction={seg.fraction:.3f}")


class TechmanPyMotionExecutor:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    async def _execute_segment_async(self, segment, stage_name: str) -> None:
        import techmanpy

        robot_cfg = self.cfg["robot"]
        async with techmanpy.connect_sct(robot_ip=robot_cfg["robot_ip"], suppress_warns=True) as conn:
            transaction = conn.start_transaction()
            if segment.robot_trajectory and segment.joint_names:
                transaction.enter_joint_pvt_mode()
                prev_time = 0.0
                points = list(segment.robot_trajectory.joint_trajectory.points)
                for pt in points:
                    positions = list(pt.positions)
                    if not positions:
                        continue
                    velocities = list(pt.velocities) if pt.velocities else [0.0] * len(positions)
                    current_time = float(pt.time_from_start.to_sec())
                    dt_ms = int(max(5.0, round((current_time - prev_time) * 1000.0)))
                    prev_time = current_time
                    transaction.add_pvt_joint_angles(
                        list(np.degrees(positions)),
                        list(np.degrees(velocities)),
                        dt_ms,
                    )
                transaction.exit_pvt_mode()
            else:
                for idx, sample in enumerate(segment.samples):
                    pose_mm_deg = pose_vec_m_rad_to_mm_deg(sample.tool_pose_vec)
                    if idx == 0:
                        transaction.move_to_point_ptp(
                            pose_mm_deg,
                            speed_perc=float(robot_cfg["ptp_speed_percent"]),
                            acceleration_duration=int(robot_cfg["ptp_acc_ms"]),
                            blending_perc=0.0,
                            use_precise_positioning=bool(robot_cfg["fine_goal"]),
                        )
                    else:
                        transaction.move_to_point_line(
                            pose_mm_deg,
                            speed=float(robot_cfg["line_speed_mps"]) * 1000.0,
                            acceleration_duration=int(robot_cfg["line_acc_ms"]),
                            blending=float(robot_cfg["blend_percent"]) / 100.0,
                            speed_is_velocity=True,
                            use_precise_positioning=bool(robot_cfg["fine_goal"]),
                        )

            tag_id = 910 if stage_name == "approach_and_grasp" else 920
            transaction.set_queue_tag(tag_id)
            transaction.wait_for_queue_tag(tag_id, timeout=int(float(robot_cfg["move_timeout_s"]) * 1000.0))
            await transaction.submit()

    def execute_stage(self, plan, stage_name: str) -> None:
        segments = plan.approach_segments if stage_name == "approach_and_grasp" else plan.lift_segments
        for seg in segments:
            asyncio.run(self._execute_segment_async(seg, stage_name))


class RosServiceMotionExecutor:
    def __init__(self, cfg: dict):
        if rospy is None:
            raise RuntimeError("目前環境沒有 rospy，無法使用 ROS set_positions")
        ros_log_dir = Path(__file__).resolve().parents[2] / "logs" / "roslog"
        ros_log_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("ROS_LOG_DIR", str(ros_log_dir))
        if not rospy.core.is_initialized():
            rospy.init_node("grasp_motion_node", anonymous=True, disable_signals=True)
        self.cfg = cfg
        self.service_name = "/tm_driver/set_positions"
        rospy.wait_for_service(self.service_name, timeout=3.0)
        self.proxy = rospy.ServiceProxy(self.service_name, SetPositions)

    def _call(self, motion_type: int, pose_vec, velocity: float) -> None:
        req = SetPositionsRequest()
        req.motion_type = motion_type
        req.positions = pose_vec
        req.velocity = velocity
        req.acc_time = float(self.cfg["robot"]["line_acc_ms"]) / 1000.0
        req.blend_percentage = int(self.cfg["robot"]["blend_percent"])
        req.fine_goal = bool(self.cfg["robot"]["fine_goal"])
        resp = self.proxy(req)
        if not resp.ok:
            raise RuntimeError("TM ROS set_positions 回傳 ok=False")

    def execute_stage(self, plan, stage_name: str) -> None:
        stage_waypoints = plan.approach_waypoints if stage_name == "approach_and_grasp" else plan.lift_waypoints
        for idx, wp in enumerate(stage_waypoints):
            pose = wp.tool_pose_vec
            if idx == 0 and wp.stage == "pregrasp":
                self._call(SetPositionsRequest.PTP_T, pose, float(self.cfg["robot"]["ptp_velocity_mps"]))
            else:
                self._call(SetPositionsRequest.LINE_T, pose, float(self.cfg["robot"]["line_speed_mps"]))
            time.sleep(0.05)


def build_motion_executor(cfg: dict):
    if cfg["system"]["dry_run"]:
        return DryRunMotionExecutor(cfg)

    backend = cfg["robot"]["motion_backend"]
    if backend == "techmanpy":
        return TechmanPyMotionExecutor(cfg)
    if backend == "ros_set_positions":
        return RosServiceMotionExecutor(cfg)
    raise ValueError(f"未知運動後端：{backend}")
