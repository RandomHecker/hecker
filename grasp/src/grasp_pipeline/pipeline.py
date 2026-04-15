#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .config import load_config
from .detection import DetectionResult, RealsenseYoloDetector
from .geometry import pose_vec_m_rad_to_pretty, transform_pose_to_vec_m_rad
from .gripper import build_gripper
from .handeye import camera_pose_in_base, camera_point_to_base, load_handeye
from .motion import build_motion_executor
from .planner import GraspPlanner
from .sources import ToolPoseSample, parse_pose_xyz_rpy_deg, wait_for_tool_pose_ros
from .visualization import save_comparison_json, save_comparison_plot


class AutoGraspPipeline:
    def __init__(self, config_path: str | Path):
        self.cfg = load_config(config_path)
        self.project_root = Path(self.cfg["project_root"])
        self.save_dir = Path(self.cfg["system"]["save_dir"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.planner = GraspPlanner(self.cfg)

    def _make_run_prefix(self, prefix: Optional[str] = None) -> str:
        if prefix:
            return prefix
        return time.strftime("grasp_%Y%m%d_%H%M%S")

    def obtain_tool_pose(self, tool_pose_xyz_rpy_deg: Optional[Iterable[float]]) -> ToolPoseSample:
        if tool_pose_xyz_rpy_deg is not None:
            T = parse_pose_xyz_rpy_deg(tool_pose_xyz_rpy_deg)
            return ToolPoseSample(T_base_tool=T, source="CLI", stamp=time.time())

        source = self.cfg["robot"]["tool_pose_source"]
        if source == "ros_topic":
            return wait_for_tool_pose_ros(self.cfg["robot"]["tool_pose_topic"])
        raise ValueError(f"未知工具姿態來源：{source}")

    def obtain_camera_detection(
        self,
        live_d455: bool,
        object_point_camera_m: Optional[Iterable[float]],
        target_class: Optional[str],
        run_prefix: str,
    ) -> DetectionResult:
        if object_point_camera_m is not None:
            return DetectionResult(
                class_name=target_class or "manual_object",
                confidence=1.0,
                point_camera_m=np.array(list(object_point_camera_m), dtype=np.float64),
                bbox_xyxy=np.zeros(4, dtype=np.float64),
                image_path=None,
            )

        if not live_d455:
            raise ValueError("未提供 --object-point-camera 時，必須加上 --live-d455")

        detector = RealsenseYoloDetector(self.cfg["camera"])
        out_dir = self.save_dir / run_prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        return detector.detect(target_class or self.cfg["camera"]["target_class"], out_dir)

    def build_scene_item(
        self,
        handeye_path: str,
        tool_pose_sample: ToolPoseSample,
        detection: DetectionResult,
    ) -> Dict:
        calib = load_handeye(handeye_path)
        T_base_tool = tool_pose_sample.T_base_tool
        T_base_camera = camera_pose_in_base(T_base_tool, calib)
        object_surface_base = camera_point_to_base(T_base_tool, detection.point_camera_m, calib)
        plan = self.planner.plan(object_surface_base, T_base_tool)
        current_T_base_ee = tool_pose_sample.T_base_tool @ self.planner.T_tool_ee
        return {
            "label": calib.name,
            "handeye_path": calib.path,
            "calib": calib,
            "T_base_tool": T_base_tool,
            "T_base_camera": T_base_camera,
            "T_base_ee": current_T_base_ee,
            "object_surface_base_m": object_surface_base,
            "plan": plan,
        }

    def compare_handeye(
        self,
        tool_pose_xyz_rpy_deg: Optional[Iterable[float]] = None,
        object_point_camera_m: Optional[Iterable[float]] = None,
        live_d455: bool = False,
        target_class: Optional[str] = None,
        run_prefix: Optional[str] = None,
    ) -> Dict:
        run_prefix = self._make_run_prefix(run_prefix)
        out_dir = self.save_dir / run_prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        tool_pose_sample = self.obtain_tool_pose(tool_pose_xyz_rpy_deg)
        detection = self.obtain_camera_detection(live_d455, object_point_camera_m, target_class, run_prefix)
        items = [
            self.build_scene_item(handeye_path, tool_pose_sample, detection)
            for handeye_path in self.cfg["handeye"]["compare"]
        ]
        png_path = save_comparison_plot(items, out_dir / "handeye_compare.png")
        json_path = save_comparison_json(items, out_dir / "handeye_compare.json")
        return {
            "run_prefix": run_prefix,
            "output_dir": str(out_dir),
            "png_path": png_path,
            "json_path": json_path,
            "tool_pose_source": tool_pose_sample.source,
            "detection": detection,
            "items": items,
        }

    def plan_selected_handeye(
        self,
        tool_pose_xyz_rpy_deg: Optional[Iterable[float]] = None,
        object_point_camera_m: Optional[Iterable[float]] = None,
        live_d455: bool = False,
        target_class: Optional[str] = None,
        run_prefix: Optional[str] = None,
    ) -> Dict:
        run_prefix = self._make_run_prefix(run_prefix)
        out_dir = self.save_dir / run_prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        tool_pose_sample = self.obtain_tool_pose(tool_pose_xyz_rpy_deg)
        detection = self.obtain_camera_detection(live_d455, object_point_camera_m, target_class, run_prefix)
        item = self.build_scene_item(self.cfg["handeye"]["selected"], tool_pose_sample, detection)
        png_path = save_comparison_plot([item], out_dir / "selected_handeye_preview.png")
        json_path = save_comparison_json([item], out_dir / "selected_handeye_preview.json")
        return {
            "run_prefix": run_prefix,
            "output_dir": str(out_dir),
            "png_path": png_path,
            "json_path": json_path,
            "tool_pose_source": tool_pose_sample.source,
            "detection": detection,
            "item": item,
        }

    def execute_selected_handeye(
        self,
        tool_pose_xyz_rpy_deg: Optional[Iterable[float]] = None,
        object_point_camera_m: Optional[Iterable[float]] = None,
        live_d455: bool = False,
        target_class: Optional[str] = None,
        run_prefix: Optional[str] = None,
    ) -> Dict:
        preview = self.plan_selected_handeye(
            tool_pose_xyz_rpy_deg=tool_pose_xyz_rpy_deg,
            object_point_camera_m=object_point_camera_m,
            live_d455=live_d455,
            target_class=target_class,
            run_prefix=run_prefix,
        )
        item = preview["item"]
        plan = item["plan"]
        gripper = build_gripper(self.cfg)
        motion = build_motion_executor(self.cfg)

        if self.cfg["gripper"]["activate_on_start"]:
            gripper.activate()
        gripper.open()
        motion.execute_stage(plan, "approach_and_grasp")
        gripper.close()
        motion.execute_stage(plan, "lift")
        return preview


def build_summary_lines(result: Dict, compare_mode: bool) -> List[str]:
    lines: List[str] = []
    if compare_mode:
        items = result["items"]
    else:
        items = [result["item"]]
    lines.append(f"輸出資料夾：{result['output_dir']}")
    lines.append(f"preview 圖：{result['png_path']}")
    lines.append(f"preview JSON：{result['json_path']}")
    det = result["detection"]
    lines.append(
        "相機點位：[{:.4f}, {:.4f}, {:.4f}] m，類別={}，信心={:.3f}".format(
            det.point_camera_m[0],
            det.point_camera_m[1],
            det.point_camera_m[2],
            det.class_name,
            det.confidence,
        )
    )
    if det.image_path:
        lines.append(f"偵測截圖：{det.image_path}")
    for item in items:
        lines.append(f"[{item['label']}] handeye={item['handeye_path']}")
        lines.append(
            "  object(base) = [{:.4f}, {:.4f}, {:.4f}] m".format(
                item["object_surface_base_m"][0],
                item["object_surface_base_m"][1],
                item["object_surface_base_m"][2],
            )
        )
        lines.append(
            "  current tool_pose = {}".format(
                pose_vec_m_rad_to_pretty(transform_pose_to_vec_m_rad(item["T_base_tool"]))
            )
        )
        lines.append(
            "  current ee_link = {}".format(
                pose_vec_m_rad_to_pretty(item["plan"].current_ee_pose_vec)
            )
        )
        lines.append(f"  planning_backend = {item['plan'].planning_backend}")
        for seg in item["plan"].trajectory_segments:
            lines.append(
                f"  segment {seg.name}: samples={len(seg.samples)} fraction={seg.fraction:.3f}"
            )
        for wp in item["plan"].waypoints:
            lines.append(f"  {wp.name}: {pose_vec_m_rad_to_pretty(wp.tool_pose_vec)}")
    return lines
