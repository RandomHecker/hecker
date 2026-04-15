#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from .geometry import transform_pose_to_vec_m_rad


def _draw_frame(ax, T: np.ndarray, name: str, axis_len: float = 0.05) -> None:
    origin = T[:3, 3]
    R = T[:3, :3]
    colors = ["r", "g", "b"]
    for idx in range(3):
        axis = origin + R[:, idx] * axis_len
        ax.plot(
            [origin[0], axis[0]],
            [origin[1], axis[1]],
            [origin[2], axis[2]],
            color=colors[idx],
            linewidth=2,
        )
    ax.text(origin[0], origin[1], origin[2], name, fontsize=9)


def _set_equal_axes(ax, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = max(0.10, float(np.max(maxs - mins)) * 0.6)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")


def save_comparison_plot(scene_items: List[Dict], out_path: str | Path) -> str:
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8 * max(1, len(scene_items)), 7))

    for idx, item in enumerate(scene_items, start=1):
        ax = fig.add_subplot(1, len(scene_items), idx, projection="3d")
        ax.set_title(item["label"])
        all_points = [np.zeros(3)]
        _draw_frame(ax, np.eye(4), "base", axis_len=0.06)
        _draw_frame(ax, item["T_base_tool"], "tool_pose", axis_len=0.05)
        _draw_frame(ax, item["T_base_ee"], "ee_link", axis_len=0.05)
        _draw_frame(ax, item["T_base_camera"], "camera", axis_len=0.05)

        obj = item["object_surface_base_m"]
        ax.scatter(obj[0], obj[1], obj[2], c="magenta", s=70, label="object")
        ax.text(obj[0], obj[1], obj[2], "object", color="magenta")
        all_points.append(obj)

        key_path = np.array([wp.T_base_tool[:3, 3] for wp in item["plan"].waypoints], dtype=np.float64)
        ax.plot(
            key_path[:, 0],
            key_path[:, 1],
            key_path[:, 2],
            color="gray",
            linewidth=1.2,
            linestyle="--",
            label="key waypoints",
        )
        for wp in item["plan"].waypoints:
            xyz = wp.T_base_tool[:3, 3]
            ax.scatter(xyz[0], xyz[1], xyz[2], s=28, color="orange")
            ax.text(xyz[0], xyz[1], xyz[2], wp.name, fontsize=8)

        for seg in item["plan"].trajectory_segments:
            if not seg.samples:
                continue
            path = np.array([sample.T_base_tool[:3, 3] for sample in seg.samples], dtype=np.float64)
            ax.plot(
                path[:, 0],
                path[:, 1],
                path[:, 2],
                linewidth=2.3,
                label=f"{seg.name} (fraction={seg.fraction:.2f})",
            )
            all_points.extend(path.tolist())

        all_points.extend(key_path.tolist())
        _set_equal_axes(ax, np.array(all_points, dtype=np.float64))
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)
    return str(out_path)


def _wp_to_dict(wp) -> Dict:
    pose = transform_pose_to_vec_m_rad(wp.T_base_tool)
    return {
        "name": wp.name,
        "stage": wp.stage,
        "tool_pose_m_rad": pose,
        "tool_pose_xyz_m": pose[:3],
        "tool_pose_rpy_deg": np.degrees(pose[3:]).tolist(),
        "ee_xyz_m": wp.T_base_ee[:3, 3].tolist(),
    }


def _segment_to_dict(seg) -> Dict:
    return {
        "name": seg.name,
        "stage": seg.stage,
        "fraction": seg.fraction,
        "joint_names": seg.joint_names or [],
        "samples": [
            {
                "time_from_start_s": sample.time_from_start_s,
                "tool_pose_m_rad": transform_pose_to_vec_m_rad(sample.T_base_tool),
                "tool_pose_xyz_m": sample.T_base_tool[:3, 3].tolist(),
                "ee_xyz_m": sample.T_base_ee[:3, 3].tolist(),
                "joint_positions_rad": sample.joint_positions_rad,
                "joint_velocities_rad_s": sample.joint_velocities_rad_s,
            }
            for sample in seg.samples
        ],
    }


def save_comparison_json(scene_items: List[Dict], out_path: str | Path) -> str:
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for item in scene_items:
        tool_pose = transform_pose_to_vec_m_rad(item["T_base_tool"])
        ee_pose = transform_pose_to_vec_m_rad(item["T_base_ee"])
        camera_pose = transform_pose_to_vec_m_rad(item["T_base_camera"])
        serializable.append(
            {
                "label": item["label"],
                "handeye_path": item["handeye_path"],
                "tool_pose_xyz_m": tool_pose[:3],
                "tool_pose_rpy_deg": np.degrees(tool_pose[3:]).tolist(),
                "ee_link_xyz_m": ee_pose[:3],
                "ee_link_rpy_deg": np.degrees(ee_pose[3:]).tolist(),
                "camera_xyz_m": camera_pose[:3],
                "camera_rpy_deg": np.degrees(camera_pose[3:]).tolist(),
                "object_surface_base_m": item["object_surface_base_m"].tolist(),
                "grasp_center_base_m": item["plan"].grasp_center_base_m.tolist(),
                "planning_backend": item["plan"].planning_backend,
                "waypoints": [_wp_to_dict(wp) for wp in item["plan"].waypoints],
                "trajectory_segments": [_segment_to_dict(seg) for seg in item["plan"].trajectory_segments],
            }
        )
    with out_path.open("w") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    return str(out_path)
