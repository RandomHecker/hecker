#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

from .geometry import (
    invert_transform,
    make_transform,
    quaternion_to_matrix,
    transform_pose_to_vec_m_rad,
)

try:
    import rospy
    import moveit_commander
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import RobotState
    from moveit_msgs.srv import GetPositionFK, GetPositionFKRequest
    from sensor_msgs.msg import JointState
except ImportError:
    rospy = None
    moveit_commander = None
    Pose = None
    RobotState = None
    GetPositionFK = None
    GetPositionFKRequest = None
    JointState = None


@dataclass
class Waypoint:
    name: str
    stage: str
    T_base_ee: np.ndarray
    T_base_tool: np.ndarray

    @property
    def tool_pose_vec(self) -> List[float]:
        return transform_pose_to_vec_m_rad(self.T_base_tool)


@dataclass
class TrajectorySample:
    time_from_start_s: float
    T_base_tool: np.ndarray
    T_base_ee: np.ndarray
    joint_positions_rad: List[float]
    joint_velocities_rad_s: List[float]

    @property
    def tool_pose_vec(self) -> List[float]:
        return transform_pose_to_vec_m_rad(self.T_base_tool)


@dataclass
class TrajectorySegment:
    name: str
    stage: str
    samples: List[TrajectorySample]
    fraction: float = 1.0
    joint_names: Optional[List[str]] = None
    robot_trajectory: object = None


@dataclass
class PlannedGrasp:
    object_surface_base_m: np.ndarray
    grasp_center_base_m: np.ndarray
    current_tool_pose_vec: List[float]
    current_ee_pose_vec: List[float]
    waypoints: List[Waypoint]
    trajectory_segments: List[TrajectorySegment]
    planning_backend: str

    @property
    def approach_waypoints(self) -> List[Waypoint]:
        return [wp for wp in self.waypoints if wp.stage in ("pregrasp", "approach", "grasp")]

    @property
    def lift_waypoints(self) -> List[Waypoint]:
        return [wp for wp in self.waypoints if wp.stage == "lift"]

    @property
    def approach_segments(self) -> List[TrajectorySegment]:
        return [seg for seg in self.trajectory_segments if seg.stage == "approach_and_grasp"]

    @property
    def lift_segments(self) -> List[TrajectorySegment]:
        return [seg for seg in self.trajectory_segments if seg.stage == "lift"]


class MoveItPathPlanner:
    def __init__(self, cfg: dict, T_tool_ee: np.ndarray):
        if moveit_commander is None or rospy is None:
            raise RuntimeError("目前環境沒有 MoveIt / rospy，無法使用正統 IK 與路徑規劃")

        ros_log_dir = Path(cfg["system"]["save_dir"]) / "roslog"
        ros_log_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("ROS_LOG_DIR", str(ros_log_dir))
        if not rospy.core.is_initialized():
            rospy.init_node("grasp_moveit_planner", anonymous=True, disable_signals=True)
        moveit_commander.roscpp_initialize([])

        planning_cfg = cfg["planning"]
        self.cfg = cfg
        self.T_tool_ee = T_tool_ee
        self.robot = moveit_commander.RobotCommander()
        self.group = moveit_commander.MoveGroupCommander(planning_cfg["group_name"])
        self.group.set_pose_reference_frame(planning_cfg["reference_frame"])
        self.group.set_end_effector_link(planning_cfg["ee_link"])
        self.group.set_planner_id(planning_cfg["planner_id"])
        self.group.set_planning_time(float(planning_cfg["planning_time_s"]))
        self.group.set_num_planning_attempts(int(planning_cfg["num_attempts"]))
        self.group.allow_replanning(bool(planning_cfg["allow_replanning"]))
        self.group.set_max_velocity_scaling_factor(float(planning_cfg["max_velocity_scaling"]))
        self.group.set_max_acceleration_scaling_factor(float(planning_cfg["max_acceleration_scaling"]))

        rospy.wait_for_service("/compute_fk", timeout=3.0)
        self.fk_srv = rospy.ServiceProxy("/compute_fk", GetPositionFK)

    def _pose_msg_from_transform(self, T: np.ndarray) -> Pose:
        from tf.transformations import quaternion_from_matrix

        pose = Pose()
        pose.position.x = float(T[0, 3])
        pose.position.y = float(T[1, 3])
        pose.position.z = float(T[2, 3])
        qx, qy, qz, qw = quaternion_from_matrix(T)
        pose.orientation.x = float(qx)
        pose.orientation.y = float(qy)
        pose.orientation.z = float(qz)
        pose.orientation.w = float(qw)
        return pose

    def _normalize_plan_result(self, plan_result):
        if isinstance(plan_result, tuple):
            success = bool(plan_result[0])
            plan = plan_result[1]
            return success, plan
        plan = plan_result
        return bool(plan.joint_trajectory.points), plan

    def _retime(self, robot_traj, start_state: RobotState):
        velocity = float(self.cfg["planning"]["max_velocity_scaling"])
        acceleration = float(self.cfg["planning"]["max_acceleration_scaling"])
        try:
            return self.group.retime_trajectory(start_state, robot_traj, velocity, acceleration)
        except TypeError:
            return self.group.retime_trajectory(start_state, robot_traj, velocity)

    def _robot_state_from_point(self, joint_names: List[str], positions: List[float]) -> RobotState:
        state = self.robot.get_current_state()
        state.joint_state = JointState()
        state.joint_state.header.stamp = rospy.Time.now()
        state.joint_state.name = list(joint_names)
        state.joint_state.position = list(positions)
        return state

    def _downsample_indices(self, total: int) -> List[int]:
        max_samples = max(2, int(self.cfg["planning"]["trajectory_samples"]))
        if total <= max_samples:
            return list(range(total))
        return np.linspace(0, total - 1, max_samples, dtype=int).tolist()

    def _fk_for_point(self, joint_names: List[str], positions: List[float]) -> np.ndarray:
        req = GetPositionFKRequest()
        req.header.frame_id = self.cfg["planning"]["reference_frame"]
        req.fk_link_names = [self.cfg["planning"]["ee_link"]]
        req.robot_state = self._robot_state_from_point(joint_names, positions)
        resp = self.fk_srv(req)
        if resp.error_code.val != resp.error_code.SUCCESS or not resp.pose_stamped:
            raise RuntimeError("MoveIt FK 計算失敗，無法生成 preview 軌跡")
        pose = resp.pose_stamped[0].pose
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quaternion_to_matrix(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        T[:3, 3] = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64)
        return T

    def _traj_to_segment(self, name: str, stage: str, robot_traj, fraction: float = 1.0) -> TrajectorySegment:
        joint_names = list(robot_traj.joint_trajectory.joint_names)
        points = list(robot_traj.joint_trajectory.points)
        samples: List[TrajectorySample] = []
        for idx in self._downsample_indices(len(points)):
            pt = points[idx]
            T_base_tool = self._fk_for_point(joint_names, list(pt.positions))
            T_base_ee = T_base_tool @ self.T_tool_ee
            velocities = list(pt.velocities) if pt.velocities else [0.0] * len(joint_names)
            samples.append(
                TrajectorySample(
                    time_from_start_s=float(pt.time_from_start.to_sec()),
                    T_base_tool=T_base_tool,
                    T_base_ee=T_base_ee,
                    joint_positions_rad=list(pt.positions),
                    joint_velocities_rad_s=velocities,
                )
            )
        return TrajectorySegment(
            name=name,
            stage=stage,
            samples=samples,
            fraction=float(fraction),
            joint_names=joint_names,
            robot_trajectory=robot_traj,
        )

    def _plan_pose_goal(self, target_tool_T: np.ndarray):
        self.group.set_start_state_to_current_state()
        self.group.set_pose_target(self._pose_msg_from_transform(target_tool_T))
        success, plan = self._normalize_plan_result(self.group.plan())
        self.group.clear_pose_targets()
        if not success or not plan.joint_trajectory.points:
            raise RuntimeError("MoveIt 無法規劃到 pregrasp，請檢查手眼、姿態與可達性")
        start_state = self.robot.get_current_state()
        return self._retime(plan, start_state)

    def _plan_cartesian(self, start_state: RobotState, tool_targets: List[np.ndarray], stage_name: str):
        self.group.set_start_state(start_state)
        pose_waypoints = [self._pose_msg_from_transform(T) for T in tool_targets]
        plan, fraction = self.group.compute_cartesian_path(
            pose_waypoints,
            float(self.cfg["planning"]["cartesian_eef_step_m"]),
            float(self.cfg["planning"]["cartesian_jump_threshold"]),
        )
        if fraction < float(self.cfg["planning"]["min_cartesian_fraction"]):
            raise RuntimeError(f"{stage_name} 的 Cartesian path 完成率只有 {fraction:.3f}")
        return self._retime(plan, start_state), float(fraction)

    def plan(
        self,
        pregrasp_wp: Waypoint,
        grasp_wp: Waypoint,
        approach_samples: List[Waypoint],
        lift_samples: List[Waypoint],
    ) -> List[TrajectorySegment]:
        pregrasp_plan = self._plan_pose_goal(pregrasp_wp.T_base_tool)
        last_pre = pregrasp_plan.joint_trajectory.points[-1]
        pre_state = self._robot_state_from_point(
            list(pregrasp_plan.joint_trajectory.joint_names),
            list(last_pre.positions),
        )

        approach_targets = [wp.T_base_tool for wp in approach_samples] + [grasp_wp.T_base_tool]
        approach_plan, approach_fraction = self._plan_cartesian(pre_state, approach_targets, "approach")

        last_app = approach_plan.joint_trajectory.points[-1]
        app_state = self._robot_state_from_point(
            list(approach_plan.joint_trajectory.joint_names),
            list(last_app.positions),
        )

        lift_targets = [wp.T_base_tool for wp in lift_samples]
        lift_plan, lift_fraction = self._plan_cartesian(app_state, lift_targets, "lift")

        return [
            self._traj_to_segment("pregrasp_plan", "approach_and_grasp", pregrasp_plan, 1.0),
            self._traj_to_segment("cartesian_approach", "approach_and_grasp", approach_plan, approach_fraction),
            self._traj_to_segment("cartesian_lift", "lift", lift_plan, lift_fraction),
        ]


class GraspPlanner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        tool_to_ee_cfg = cfg["frames"]["tool_to_ee"]
        self.T_tool_ee = make_transform(
            tool_to_ee_cfg["xyz_m"],
            np.radians(tool_to_ee_cfg["rpy_deg"]).tolist(),
        )
        self.T_ee_tool = invert_transform(self.T_tool_ee)
        self.backend = cfg.get("planning", {}).get("backend", "geometry")
        self.moveit_planner = MoveItPathPlanner(cfg, self.T_tool_ee) if self.backend == "moveit" else None

    def _build_target_ee_rotation(self, T_base_tool_current: np.ndarray) -> np.ndarray:
        grasp_cfg = self.cfg["grasp"]
        if grasp_cfg["use_current_tool_orientation"]:
            return T_base_tool_current[:3, :3].copy()
        fixed_rpy = np.radians(grasp_cfg["fixed_grasp_rpy_deg"]).tolist()
        return make_transform([0.0, 0.0, 0.0], fixed_rpy)[:3, :3]

    def _build_pose_waypoint(self, name: str, stage: str, xyz: np.ndarray, R_base_ee: np.ndarray) -> Waypoint:
        T_base_ee = np.eye(4, dtype=np.float64)
        T_base_ee[:3, :3] = R_base_ee
        T_base_ee[:3, 3] = xyz
        return Waypoint(
            name=name,
            stage=stage,
            T_base_ee=T_base_ee,
            T_base_tool=T_base_ee @ self.T_ee_tool,
        )

    def _build_linear_samples(
        self,
        name_prefix: str,
        stage: str,
        start_xyz: np.ndarray,
        end_xyz: np.ndarray,
        R_base_ee: np.ndarray,
        count: int,
    ) -> List[Waypoint]:
        out: List[Waypoint] = []
        total = max(1, int(count))
        for idx in range(1, total + 1):
            alpha = float(idx) / float(total)
            xyz = (1.0 - alpha) * start_xyz + alpha * end_xyz
            out.append(self._build_pose_waypoint(f"{name_prefix}_{idx}", stage, xyz, R_base_ee))
        return out

    def _fallback_segments(self, waypoints: List[Waypoint]) -> List[TrajectorySegment]:
        segments: List[TrajectorySegment] = []
        grouped = {
            "approach_and_grasp": [wp for wp in waypoints if wp.stage in ("pregrasp", "approach", "grasp")],
            "lift": [wp for wp in waypoints if wp.stage == "lift"],
        }
        for stage, stage_points in grouped.items():
            samples = [
                TrajectorySample(
                    time_from_start_s=float(idx),
                    T_base_tool=wp.T_base_tool,
                    T_base_ee=wp.T_base_ee,
                    joint_positions_rad=[],
                    joint_velocities_rad_s=[],
                )
                for idx, wp in enumerate(stage_points)
            ]
            segments.append(TrajectorySegment(name=stage, stage=stage, samples=samples, fraction=1.0))
        return segments

    def plan(
        self,
        object_surface_base_m: np.ndarray,
        T_base_tool_current: np.ndarray,
    ) -> PlannedGrasp:
        grasp_cfg = self.cfg["grasp"]
        R_base_ee = self._build_target_ee_rotation(T_base_tool_current)
        approach_dir = R_base_ee[:, 2]
        local_surface_offset = np.array(grasp_cfg["surface_offset_local_m"], dtype=np.float64)
        world_surface_offset = R_base_ee @ local_surface_offset
        grasp_center = (
            np.array(object_surface_base_m, dtype=np.float64).reshape(3)
            + world_surface_offset
            + approach_dir * float(grasp_cfg["descend_along_approach_m"])
        )
        pregrasp_xyz = grasp_center - approach_dir * float(grasp_cfg["approach_offset_m"])
        lift_xyz = grasp_center - approach_dir * float(grasp_cfg["lift_offset_m"])

        current_T_base_ee = T_base_tool_current @ self.T_tool_ee
        current_tool_pose_vec = transform_pose_to_vec_m_rad(T_base_tool_current)
        current_ee_pose_vec = transform_pose_to_vec_m_rad(current_T_base_ee)

        pregrasp_wp = self._build_pose_waypoint("pregrasp", "pregrasp", pregrasp_xyz, R_base_ee)
        grasp_wp = self._build_pose_waypoint("grasp", "grasp", grasp_center, R_base_ee)
        lift_wp = self._build_pose_waypoint("lift_target", "lift", lift_xyz, R_base_ee)
        approach_samples = self._build_linear_samples(
            "approach",
            "approach",
            pregrasp_xyz,
            grasp_center,
            R_base_ee,
            int(grasp_cfg["approach_samples"]),
        )
        lift_samples = self._build_linear_samples(
            "lift",
            "lift",
            grasp_center,
            lift_xyz,
            R_base_ee,
            int(grasp_cfg["lift_samples"]),
        )
        waypoints = [pregrasp_wp, grasp_wp, lift_wp] + approach_samples + lift_samples

        if self.moveit_planner is not None:
            trajectory_segments = self.moveit_planner.plan(
                pregrasp_wp=pregrasp_wp,
                grasp_wp=grasp_wp,
                approach_samples=approach_samples,
                lift_samples=lift_samples,
            )
        else:
            trajectory_segments = self._fallback_segments(waypoints)

        return PlannedGrasp(
            object_surface_base_m=np.array(object_surface_base_m, dtype=np.float64).reshape(3),
            grasp_center_base_m=grasp_center,
            current_tool_pose_vec=current_tool_pose_vec,
            current_ee_pose_vec=current_ee_pose_vec,
            waypoints=waypoints,
            trajectory_segments=trajectory_segments,
            planning_backend=self.backend,
        )
