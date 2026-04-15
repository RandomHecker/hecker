#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class DetectionResult:
    class_name: str
    confidence: float
    point_camera_m: np.ndarray
    bbox_xyxy: np.ndarray
    image_path: Optional[str]


class RealsenseYoloDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def detect(self, target_class: Optional[str], out_dir: Path) -> DetectionResult:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("請先安裝 pyrealsense2，才能使用 D455 偵測") from exc
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("請先安裝 ultralytics，才能載入 YOLO11 模型") from exc

        model = YOLO(self.cfg["model_path"])
        pipe = rs.pipeline()
        align = rs.align(rs.stream.color)
        rs_cfg = rs.config()
        rs_cfg.enable_stream(
            rs.stream.color,
            int(self.cfg["width"]),
            int(self.cfg["height"]),
            rs.format.bgr8,
            int(self.cfg["fps"]),
        )
        rs_cfg.enable_stream(
            rs.stream.depth,
            int(self.cfg["width"]),
            int(self.cfg["height"]),
            rs.format.z16,
            int(self.cfg["fps"]),
        )

        profile = pipe.start(rs_cfg)
        image_path = None
        try:
            for _ in range(int(self.cfg["warmup_frames"])):
                pipe.wait_for_frames()

            frames = align.process(pipe.wait_for_frames())
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                raise RuntimeError("D455 沒有回傳完整 color/depth frame")

            intr = color_frame.profile.as_video_stream_profile().intrinsics
            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())
            results = model.predict(color, conf=float(self.cfg["confidence_threshold"]), verbose=False)
            if not results:
                raise RuntimeError("YOLO 沒有回傳任何結果")

            result = results[0]
            if result.boxes is None or len(result.boxes) == 0:
                raise RuntimeError("YOLO 沒有找到任何物件")

            best = None
            best_conf = -1.0
            names = result.names
            for box in result.boxes:
                conf = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                cls_name = names[cls_id]
                if target_class and cls_name != target_class:
                    continue
                if conf > best_conf:
                    best_conf = conf
                    best = (cls_name, box)

            if best is None:
                raise RuntimeError(f"沒有找到指定類別：{target_class}")

            cls_name, box = best
            xyxy = box.xyxy[0].cpu().numpy().astype(np.int32)
            center_u = int((xyxy[0] + xyxy[2]) * 0.5)
            center_v = int((xyxy[1] + xyxy[3]) * 0.5)

            patch = max(1, int(self.cfg["depth_patch"]) // 2)
            u1 = max(0, center_u - patch)
            u2 = min(depth.shape[1], center_u + patch + 1)
            v1 = max(0, center_v - patch)
            v2 = min(depth.shape[0], center_v + patch + 1)
            depth_patch = depth[v1:v2, u1:u2].astype(np.float64) / 1000.0
            valid = depth_patch[
                (depth_patch > float(self.cfg["min_depth_m"]))
                & (depth_patch < float(self.cfg["max_depth_m"]))
            ]
            if valid.size == 0:
                raise RuntimeError("目標中心附近沒有有效深度，請調整視角或光照")

            depth_m = float(np.median(valid))
            point_camera = np.array(
                rs.rs2_deproject_pixel_to_point(intr, [float(center_u), float(center_v)], depth_m),
                dtype=np.float64,
            )

            preview = color.copy()
            cv2.rectangle(preview, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
            text = f"{cls_name} {best_conf:.2f} z={depth_m:.3f}m"
            cv2.putText(preview, text, (xyxy[0], max(25, xyxy[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.circle(preview, (center_u, center_v), 4, (0, 0, 255), -1)
            image_path = str((out_dir / "latest_detection.png").resolve())
            cv2.imwrite(image_path, preview)

            return DetectionResult(
                class_name=cls_name,
                confidence=best_conf,
                point_camera_m=point_camera,
                bbox_xyxy=xyxy.astype(np.float64),
                image_path=image_path,
            )
        finally:
            pipe.stop()
