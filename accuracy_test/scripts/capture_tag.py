#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
以 D455 取得彩色+深度影像並偵測 AprilTag，輸出目標角點的 3D 座標（camera frame）與時間戳。
支援簡單的深度中值濾波與時間窗平滑，可作為手眼標定與對位前置檢查。
"""

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

try:
    from pupil_apriltags import Detector
except ImportError:
    Detector = None


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTR = ROOT / "config" / "camera_intrinsics_d455.yaml"
DEFAULT_TAG_CFG = ROOT / "config" / "tag_config.yaml"


def load_yaml(path: Path) -> Dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def pick_corner(detection, target: str) -> Tuple[float, float]:
    """回傳指定角點像素座標（u, v），左上角為 (0,0)。"""
    # detection.corners 順序：時計向量 starting at top-left? pupil_apriltags: (c0,c1,c2,c3) = (top-left, top-right, bottom-right, bottom-left)
    corners = detection.corners
    mapping = {
        "top_left": 0,
        "top_right": 1,
        "bottom_right": 2,
        "bottom_left": 3,
    }
    idx = mapping.get(target)
    if idx is None:
        raise ValueError(f"未知角點名稱: {target}")
    return corners[idx][0], corners[idx][1]


def pixel_to_cam(u: float, v: float, z: float, intr: Dict) -> np.ndarray:
    """將像素 + 深度轉成相機座標 (m)。"""
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="D455 + AprilTag 角點 3D 量測")
    parser.add_argument("--intrinsics", default=str(DEFAULT_INTR), help="相機內參 YAML 路徑")
    parser.add_argument("--tag-config", default=str(DEFAULT_TAG_CFG), help="AprilTag 參數 YAML 路徑")
    parser.add_argument("--device-serial", default=None, help="指定 D455 序號（可選）")
    parser.add_argument("--max-frames", type=int, default=0, help="處理幀數上限，0 代表無限直到偵測到 tag")
    parser.add_argument("--temporal-window", type=int, default=5, help="時間窗平均長度")
    parser.add_argument("--depth-neighborhood", type=int, default=3, help="角點鄰域邊長像素半徑（box = (2r+1)^2）")
    parser.add_argument("--save-npz", default=None, help="若指定，將最後一筆資料儲存為 npz（含彩色/深度/3D點）")
    args = parser.parse_args()

    intr = load_yaml(Path(args.intrinsics))
    tag_cfg = load_yaml(Path(args.tag_config))
    target_corner = tag_cfg.get("target_corner", "top_left")
    max_depth_jump = float(tag_cfg.get("max_depth_jump", 0.01))
    median_kernel = int(tag_cfg.get("median_kernel", 5))
    depth_scale = float(intr.get("depth_scale", 0.001))

    if rs is None:
        sys.exit("請先安裝 pyrealsense2")
    if Detector is None:
        sys.exit("請先安裝 pupil_apriltags")

    det = Detector(families="tag36h11")

    pipeline = rs.pipeline()
    cfg = rs.config()
    if args.device_serial:
        cfg.enable_device(args.device_serial)
    cfg.enable_stream(rs.stream.color, int(intr["width"]), int(intr["height"]), rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, int(intr["width"]), int(intr["height"]), rs.format.z16, 30)
    profile = pipeline.start(cfg)
    align = rs.align(rs.stream.color)
    depth_sensor = profile.get_device().first_depth_sensor()
    # 若未指定 depth_scale，採用裝置回報
    if "depth_scale" not in intr or intr["depth_scale"] is None:
        depth_scale = depth_sensor.get_depth_scale()

    temporal_buf = deque(maxlen=args.temporal_window)
    frame_count = 0

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color = np.asanyarray(aligned.get_color_frame().get_data())
            depth = np.asanyarray(aligned.get_depth_frame().get_data()).astype(np.float32) * depth_scale
            gray = color[:, :, ::-1]  # BGR -> RGB

            detections = det.detect(
                gray,
                estimate_tag_pose=False,
                camera_params=[intr["fx"], intr["fy"], intr["cx"], intr["cy"]],
                tag_size=tag_cfg.get("tag_size_m", 0.045),
            )
            frame_count += 1
            if args.max_frames and frame_count > args.max_frames:
                print("未在限制幀數內偵測到 tag", file=sys.stderr)
                break

            if not detections:
                continue

            # 只處理第一個匹配 tag_id 的偵測
            selected = None
            for d in detections:
                if tag_cfg.get("tag_id", d.tag_id) == d.tag_id:
                    selected = d
                    break
            if selected is None:
                continue

            u, v = pick_corner(selected, target_corner)
            u_i, v_i = int(round(u)), int(round(v))
            r = args.depth_neighborhood
            u0, u1 = max(0, u_i - r), min(depth.shape[1], u_i + r + 1)
            v0, v1 = max(0, v_i - r), min(depth.shape[0], v_i + r + 1)
            patch = depth[v0:v1, u0:u1]

            # 去除 0 (無效) 後取中位數
            valid = patch[patch > 0]
            if valid.size == 0:
                continue
            z_med = float(np.median(valid))

            # 簡單深度離群檢查：若角點中心與鄰域相差過大則略過
            z_center = float(depth[v_i, u_i])
            if z_center > 0 and abs(z_center - z_med) > max_depth_jump:
                continue
            z_use = z_med if z_center == 0 else z_center

            pt_cam = pixel_to_cam(u, v, z_use, intr)
            temporal_buf.append(pt_cam)
            pt_smoothed = np.mean(np.stack(temporal_buf, axis=0), axis=0)

            result = {
                "u": u,
                "v": v,
                "z": z_use,
                "point_cam_m": pt_smoothed.tolist(),
                "frame_id": intr.get("frame_id", "d455_color_optical_frame"),
                "tag_id": selected.tag_id,
                "corner": target_corner,
                "depth_median_window": valid.size,
                "depth_scale": depth_scale,
            }
            print(json.dumps(result, ensure_ascii=False))
            sys.stdout.flush()

            if args.save_npz:
                np.savez(
                    args.save_npz,
                    color=color,
                    depth=depth,
                    point_cam=pt_smoothed,
                    intrinsics=np.array([intr["fx"], intr["fy"], intr["cx"], intr["cy"]], dtype=np.float32),
                )
                print(f"已儲存 npz 至 {args.save_npz}")
                break

    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
