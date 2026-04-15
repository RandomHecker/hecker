#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "system": {
        "dry_run": True,
        "save_dir": "logs",
    },
    "handeye": {
        "selected": "config/handeye_result_code.yaml",
        "compare": [
            "config/handeye_result_code.yaml",
            "config/handeye_result_hand.yaml",
        ],
    },
        "robot": {
            "tool_pose_source": "ros_topic",
            "tool_pose_topic": "/tool_pose",
            "motion_backend": "techmanpy",
            "robot_ip": "192.168.0.2",
            "move_timeout_s": 30.0,
            "ptp_speed_percent": 0.08,
            "ptp_velocity_mps": 0.05,
            "ptp_acc_ms": 200,
            "line_speed_mps": 0.05,
            "line_acc_ms": 200,
            "blend_percent": 15,
            "fine_goal": True,
    },
    "gripper": {
        "backend": "robotiq_2f_topic",
        "topic_2f": "/Robotiq2FGripperRobotOutput",
        "topic_85": "/gripper/cmd",
        "activate_on_start": True,
        "open_value": 0,
        "close_value": 235,
        "speed_value": 255,
        "force_value": 180,
        "open_wait_s": 0.8,
        "close_wait_s": 1.0,
        "robotiq_85_open_m": 0.085,
        "robotiq_85_close_m": 0.0,
        "robotiq_85_speed_mps": 0.03,
        "robotiq_85_force_n": 120.0,
    },
    "camera": {
        "width": 1280,
        "height": 720,
        "fps": 30,
        "confidence_threshold": 0.35,
        "depth_patch": 9,
        "min_depth_m": 0.10,
        "max_depth_m": 1.50,
        "warmup_frames": 20,
        "model_path": "reducer_tool.pt",
        "target_class": None,
    },
    "frames": {
        "tool_to_ee": {
            "xyz_m": [0.100, 0.0, 0.0],
            "rpy_deg": [0.0, 0.0, 0.0],
        }
    },
    "grasp": {
        "use_current_tool_orientation": True,
        "fixed_grasp_rpy_deg": [180.0, 0.0, 90.0],
        "surface_offset_local_m": [0.0, 0.0, 0.0],
        "descend_along_approach_m": 0.0,
        "approach_offset_m": 0.10,
        "lift_offset_m": 0.12,
        "approach_samples": 4,
        "lift_samples": 4,
    },
    "planning": {
        "backend": "moveit",
        "group_name": "tmr_arm",
        "reference_frame": "base",
        "ee_link": "tool0",
        "planner_id": "RRTConnectkConfigDefault",
        "planning_time_s": 3.0,
        "num_attempts": 8,
        "allow_replanning": True,
        "max_velocity_scaling": 0.15,
        "max_acceleration_scaling": 0.15,
        "cartesian_eef_step_m": 0.005,
        "cartesian_jump_threshold": 0.0,
        "min_cartesian_fraction": 0.98,
        "trajectory_samples": 120,
    },
    "logging": {
        "save_preview_png": True,
        "save_preview_json": True,
        "save_detection_png": True,
    },
}


def _deep_update(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = value
    return dst


def _resolve_path(project_root: Path, raw_path: str) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    return str((project_root / path).resolve())


def load_config(config_path: str | Path) -> Dict[str, Any]:
    config_path = Path(config_path).resolve()
    project_root = config_path.parent.parent
    with config_path.open("r") as f:
        user_cfg = yaml.safe_load(f) or {}

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    _deep_update(cfg, user_cfg)

    cfg["project_root"] = str(project_root)
    cfg["config_path"] = str(config_path)
    cfg["system"]["save_dir"] = _resolve_path(project_root, cfg["system"]["save_dir"])
    cfg["camera"]["model_path"] = _resolve_path(project_root, cfg["camera"]["model_path"])
    cfg["handeye"]["selected"] = _resolve_path(project_root, cfg["handeye"]["selected"])
    cfg["handeye"]["compare"] = [
        _resolve_path(project_root, item) for item in cfg["handeye"]["compare"]
    ]
    return cfg
