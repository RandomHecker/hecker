#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
以 D455 偵測 ChArUco 標定板，並同步記錄 /tool_pose 形成手眼標定資料。
支援「接續儲存」功能：啟動時會自動讀取舊有的 JSON 檔案並累加資料。
操作：畫面按 s 儲存一筆樣本，ESC/ q 離開。
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

try:
    import rospy
    from geometry_msgs.msg import PoseStamped
    import tf.transformations as tft
except ImportError:
    rospy = None


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTR = ROOT / "config" / "camera_intrinsics_d455_calib.yaml"
DEFAULT_BOARD = ROOT / "config" / "charuco_board.yaml"


def load_yaml(path: Path):
    with path.open("r") as f:
        return yaml.safe_load(f)


def pose_to_matrix(pose_msg: PoseStamped):
    q = pose_msg.pose.orientation
    t = pose_msg.pose.position
    T = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
    T[0, 3] = t.x
    T[1, 3] = t.y
    T[2, 3] = t.z
    return T


def rvec_tvec_to_matrix(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T


def make_charuco_board(cfg, dictionary):
    if hasattr(cv2.aruco, "CharucoBoard_create"):
        return cv2.aruco.CharucoBoard_create(
            int(cfg["squares_x"]),
            int(cfg["squares_y"]),
            float(cfg["square_length_m"]),
            float(cfg["marker_length_m"]),
            dictionary,
        )
    return cv2.aruco.CharucoBoard(
        (int(cfg["squares_x"]), int(cfg["squares_y"])),
        float(cfg["square_length_m"]),
        float(cfg["marker_length_m"]),
        dictionary,
    )


def main():
    parser = argparse.ArgumentParser(description="ChArUco 手眼標定資料收集 (支援接續存檔)")
    parser.add_argument("--intrinsics", default=str(DEFAULT_INTR), help="相機內參 YAML")
    parser.add_argument("--board", default=str(DEFAULT_BOARD), help="ChArUco 板 YAML")
    parser.add_argument("--out", default=str(ROOT / "samples" / "handeye_samples.json"), help="輸出樣本 JSON")
    parser.add_argument("--tool-pose-topic", default="/tool_pose", help="ROS tool pose topic")
    parser.add_argument("--width", type=int, default=640, help="彩色影像寬度")
    parser.add_argument("--height", type=int, default=480, help="彩色影像高度")
    parser.add_argument("--fps", type=int, default=30, help="彩色影像 FPS")
    parser.add_argument("--device-serial", default=None, help="指定 D455 序號（可選）")
    args = parser.parse_args()

    if rs is None:
        raise SystemExit("請先安裝 pyrealsense2")
    if rospy is None:
        raise SystemExit("請在 ROS 環境下執行（需 rospy 與 /tool_pose）")
    if not hasattr(cv2, "aruco"):
        raise SystemExit("需要 opencv-contrib-python 才能使用 ArUco/ChArUco")

    # --- 載入設定 ---
    intr = load_yaml(Path(args.intrinsics))
    board_cfg = load_yaml(Path(args.board))

    dictionary_id = getattr(cv2.aruco, board_cfg["dictionary"], None)
    if dictionary_id is None:
        raise SystemExit(f"未知字典：{board_cfg['dictionary']}")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = make_charuco_board(board_cfg, dictionary)

    camera_matrix = np.array(
        [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.array(intr.get("distortion_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)

    # --- 讀取既有資料 (接續儲存邏輯) ---
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    
    if out_path.exists():
        try:
            with out_path.open("r") as f:
                data = json.load(f)
                samples = data.get("samples", [])
                print(f"--- 偵測到舊檔案：已載入 {len(samples)} 筆既有樣本 ---")
        except (json.JSONDecodeError, Exception) as e:
            print(f"--- 警告：讀取舊檔案失敗 ({e})，將建立新檔案 ---")

    # --- ROS 設定 ---
    latest_pose = {"msg": None}
    def pose_cb(msg: PoseStamped):
        latest_pose["msg"] = msg

    rospy.init_node("handeye_collect", anonymous=True)
    rospy.Subscriber(args.tool_pose_topic, PoseStamped, pose_cb, queue_size=1)

    # --- 相機設定 ---
    pipe = rs.pipeline()
    cfg = rs.config()
    if args.device_serial:
        cfg.enable_device(args.device_serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipe.start(cfg)

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE

    print("程式啟動成功。按下 's' 儲存樣本，按下 'q' 或 'ESC' 退出。")

    try:
        while not rospy.is_shutdown():
            frames = pipe.wait_for_frames()
            color_frame = frames.get_color_frame()
            color = np.asanyarray(color_frame.get_data())

            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
            preview = color.copy()
            rvec, tvec, valid_pose = None, None, False

            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(preview, corners, ids)
                retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                    corners, ids, gray, board
                )
                if retval > 0:
                    cv2.aruco.drawDetectedCornersCharuco(preview, charuco_corners, charuco_ids)
                    retval_pose, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
                        charuco_corners, charuco_ids, board, camera_matrix, dist, None, None
                    )
                    if retval_pose > 0:
                        cv2.drawFrameAxes(preview, camera_matrix, dist, rvec, tvec, 0.05)
                        valid_pose = True

            cv2.imshow("handeye_collect", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                if not valid_pose:
                    print("尚未偵測到有效 ChArUco 板，請調整位置")
                    continue
                if latest_pose["msg"] is None:
                    print(f"尚未收到 {args.tool_pose_topic}，請確認 ROS Driver 正常")
                    continue

                tool_msg = latest_pose["msg"]
                T_base_tool = pose_to_matrix(tool_msg)
                T_cam_board = rvec_tvec_to_matrix(rvec, tvec)

                sample = {
                    "timestamp": time.time(),
                    "tool_pose": {
                        "position": [tool_msg.pose.position.x, tool_msg.pose.position.y, tool_msg.pose.position.z],
                        "quat_xyzw": [
                            tool_msg.pose.orientation.x,
                            tool_msg.pose.orientation.y,
                            tool_msg.pose.orientation.z,
                            tool_msg.pose.orientation.w,
                        ],
                        "frame_id": tool_msg.header.frame_id,
                    },
                    "T_base_tool": T_base_tool.reshape(-1).tolist(),
                    "board_pose_cam": {
                        "rvec": rvec.reshape(3).tolist(),
                        "tvec": tvec.reshape(3).tolist(),
                    },
                    "T_cam_board": T_cam_board.reshape(-1).tolist(),
                }
                
                samples.append(sample)
                # 每次儲存都寫入檔案，確保資料不遺失
                with out_path.open("w") as f:
                    json.dump({"samples": samples}, f, ensure_ascii=False, indent=2)
                print(f"已儲存樣本。目前總樣本數: {len(samples)}")

    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()