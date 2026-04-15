#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
以 D455 擷取 ChArUco 標定板影像並存檔，供內參標定使用。
操作：視窗按 s 儲存當前影像，ESC/ q 離開。
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BOARD = ROOT / "config" / "charuco_board.yaml"


def load_yaml(path: Path):
    with path.open("r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="D455 ChArUco 標定板影像擷取")
    parser.add_argument("--out-dir", default="calib_charuco", help="影像輸出資料夾")
    parser.add_argument("--board", default=str(DEFAULT_BOARD), help="ChArUco 板設定 YAML")
    parser.add_argument("--width", type=int, default=640, help="彩色影像寬度")
    parser.add_argument("--height", type=int, default=480, help="彩色影像高度")
    parser.add_argument("--fps", type=int, default=30, help="彩色影像 FPS")
    parser.add_argument("--device-serial", default=None, help="指定 D455 序號（可選）")
    args = parser.parse_args()

    if rs is None:
        raise SystemExit("請先安裝 pyrealsense2")
    if not hasattr(cv2, "aruco"):
        raise SystemExit("需要 opencv-contrib-python 才能使用 ArUco/ChArUco")

    board_cfg = load_yaml(Path(args.board))
    dictionary_id = getattr(cv2.aruco, board_cfg["dictionary"], None)
    if dictionary_id is None:
        raise SystemExit(f"未知字典：{board_cfg['dictionary']}")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    if hasattr(cv2.aruco, "CharucoBoard_create"):
        board = cv2.aruco.CharucoBoard_create(
            int(board_cfg["squares_x"]),
            int(board_cfg["squares_y"]),
            float(board_cfg["square_length_m"]),
            float(board_cfg["marker_length_m"]),
            dictionary,
        )
    else:
        board = cv2.aruco.CharucoBoard(
            (int(board_cfg["squares_x"]), int(board_cfg["squares_y"])),
            float(board_cfg["square_length_m"]),
            float(board_cfg["marker_length_m"]),
            dictionary,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = rs.pipeline()
    cfg = rs.config()
    if args.device_serial:
        cfg.enable_device(args.device_serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    pipe.start(cfg)
    print(f"開始擷取，儲存目錄：{out_dir.resolve()}")
    print("按 s 儲存影像，ESC 或 q 離開")

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE

    idx = 0
    try:
        while True:
            frames = pipe.wait_for_frames()
            color_frame = frames.get_color_frame()
            color = np.asanyarray(color_frame.get_data())

            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
            preview = color.copy()

            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(preview, corners, ids)
                retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                    corners, ids, gray, board
                )
                if retval > 0:
                    cv2.aruco.drawDetectedCornersCharuco(preview, charuco_corners, charuco_ids)

            cv2.imshow("charuco_capture", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                fname = out_dir / f"img_{idx:03d}.png"
                cv2.imwrite(str(fname), color)
                idx += 1
                print(f"已儲存 {fname.name}")
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
