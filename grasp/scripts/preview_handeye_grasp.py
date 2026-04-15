#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PYTHON_SRC = PROJECT_ROOT / "src"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from grasp_pipeline.pipeline import AutoGraspPipeline, build_summary_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="比較兩份手眼標定，並繪出 base/tool_pose/ee_link/物件/waypoint 3D 圖")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "auto_grasp_config.yaml"),
        help="專案設定檔",
    )
    parser.add_argument(
        "--tool-pose",
        nargs=6,
        type=float,
        default=None,
        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
        help="直接指定目前 tool_pose，單位為 m / deg",
    )
    parser.add_argument(
        "--object-point-camera",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="直接指定物件在 camera 座標的 3D 點，單位 m",
    )
    parser.add_argument("--live-d455", action="store_true", help="使用 D455 + YOLO 即時抓物件 3D 點")
    parser.add_argument("--target-class", default=None, help="指定要抓的 YOLO 類別名稱")
    parser.add_argument("--run-prefix", default=None, help="輸出檔名前綴")
    args = parser.parse_args()

    pipeline = AutoGraspPipeline(args.config)
    result = pipeline.compare_handeye(
        tool_pose_xyz_rpy_deg=args.tool_pose,
        object_point_camera_m=args.object_point_camera,
        live_d455=args.live_d455,
        target_class=args.target_class,
        run_prefix=args.run_prefix,
    )
    for line in build_summary_lines(result, compare_mode=True):
        print(line)


if __name__ == "__main__":
    main()
