#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
以 D455 偵測 ChArUco 標定板，並自動移動手臂收集手眼標定資料。

操作方式：
  - 啟動前：請先手動把手臂移到「可以穩定看見 ChArUco 板」的位置。
  - 執行中可按：
      x：停止目前動作，略過這個姿態，繼續下一個
      q / ESC：直接結束整個收集流程
  - 也支援滑鼠點擊視窗右上角按鈕。
"""

import argparse
import json
import math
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
    from tm_msgs.srv import SetEvent, SetEventRequest
    from tm_msgs.srv import SetPositions, SetPositionsRequest
except ImportError:
    rospy = None


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTR = ROOT / "config" / "camera_intrinsics_d455_calib.yaml"
DEFAULT_BOARD = ROOT / "config" / "charuco_board.yaml"
WINDOW_NAME = "handeye_collect_auto"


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


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rpy_error_norm(rpy_a, rpy_b):
    diff = np.array([wrap_to_pi(a - b) for a, b in zip(rpy_a, rpy_b)], dtype=np.float64)
    return float(np.linalg.norm(diff))


def tool_pose_to_xyz_rpy(tool_msg: PoseStamped):
    xyz = np.array(
        [tool_msg.pose.position.x, tool_msg.pose.position.y, tool_msg.pose.position.z],
        dtype=np.float64,
    )
    quat = [
        tool_msg.pose.orientation.x,
        tool_msg.pose.orientation.y,
        tool_msg.pose.orientation.z,
        tool_msg.pose.orientation.w,
    ]
    rpy = np.array(tft.euler_from_quaternion(quat), dtype=np.float64)
    return xyz, rpy


def format_vec(vec, digits=4):
    return ",".join(f"{float(v):.{digits}f}" for v in vec)


def load_existing_samples(out_path: Path, resume: bool):
    if not resume or not out_path.exists():
        return []
    try:
        with out_path.open("r") as f:
            data = json.load(f)
        samples = data.get("samples", [])
        print(f"已載入既有樣本 {len(samples)} 筆，將接續收集。")
        return samples
    except Exception as exc:
        print(f"讀取既有樣本失敗，改以新檔案開始：{exc}")
        return []


def save_samples(out_path: Path, samples, metadata):
    with out_path.open("w") as f:
        json.dump(
            {
                "metadata": metadata,
                "samples": samples,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist):
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    preview = color.copy()
    result = {
        "preview": preview,
        "valid_pose": False,
        "corner_count": 0,
        "rvec": None,
        "tvec": None,
    }

    if ids is None or len(ids) == 0:
        return result

    cv2.aruco.drawDetectedMarkers(preview, corners, ids)
    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(corners, ids, gray, board)
    if retval <= 0 or charuco_ids is None or len(charuco_ids) == 0:
        return result

    corner_count = int(len(charuco_ids))
    cv2.aruco.drawDetectedCornersCharuco(preview, charuco_corners, charuco_ids)
    retval_pose, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
        charuco_corners,
        charuco_ids,
        board,
        camera_matrix,
        dist,
        None,
        None,
    )
    result["corner_count"] = corner_count

    if retval_pose > 0:
        cv2.drawFrameAxes(preview, camera_matrix, dist, rvec, tvec, 0.05)
        result["valid_pose"] = True
        result["rvec"] = rvec
        result["tvec"] = tvec

    return result


def build_candidate_offset(index, args):
    k = index + 1
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    ring_levels = [0.25, 0.45, 0.65, 0.85, 1.0]
    ring = ring_levels[index % len(ring_levels)]
    angle = k * golden_angle

    x = args.trans_range * ring * math.cos(angle)
    y = args.trans_range * ring * math.sin(angle)
    z = args.z_range * math.sin(0.73 * k)

    roll_range = math.radians(args.roll_range_deg)
    pitch_range = math.radians(args.pitch_range_deg)
    yaw_range = math.radians(args.yaw_range_deg)
    roll = roll_range * math.sin(0.61 * k)
    pitch = pitch_range * math.cos(0.87 * k)
    yaw = yaw_range * math.sin(1.11 * k)

    return np.array([x, y, z], dtype=np.float64), np.array([roll, pitch, yaw], dtype=np.float64)


def in_workspace(xyz, args):
    if args.xmin is not None and xyz[0] < args.xmin:
        return False
    if args.xmax is not None and xyz[0] > args.xmax:
        return False
    if args.ymin is not None and xyz[1] < args.ymin:
        return False
    if args.ymax is not None and xyz[1] > args.ymax:
        return False
    if args.zmin is not None and xyz[2] < args.zmin:
        return False
    if args.zmax is not None and xyz[2] > args.zmax:
        return False
    return True


def draw_button(image, ui_state, name, label, x1, y1, x2, y2, color):
    cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(image, label, (x1 + 12, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ui_state["buttons"][name] = (x1, y1, x2, y2)


def draw_overlay(image, lines, ui_state):
    ui_state["buttons"] = {}
    panel_h = 28 * len(lines) + 20
    cv2.rectangle(image, (8, 8), (image.shape[1] - 8, 8 + panel_h), (20, 20, 20), -1)
    cv2.rectangle(image, (8, 8), (image.shape[1] - 8, 8 + panel_h), (120, 120, 120), 1)

    for idx, line in enumerate(lines):
        y = 32 + idx * 26
        cv2.putText(image, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)

    button_y1 = panel_h + 20
    button_y2 = button_y1 + 40
    draw_button(image, ui_state, "skip", "Skip(x)", image.shape[1] - 250, button_y1, image.shape[1] - 140, button_y2, (40, 110, 200))
    draw_button(image, ui_state, "stop", "Stop(q)", image.shape[1] - 125, button_y1, image.shape[1] - 15, button_y2, (30, 30, 180))


def make_mouse_callback(ui_state):
    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, (x1, y1, x2, y2) in ui_state["buttons"].items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if name == "skip":
                    ui_state["skip_requested"] = True
                elif name == "stop":
                    ui_state["stop_requested"] = True
                break

    return on_mouse


def poll_user_input(ui_state):
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        ui_state["stop_requested"] = True
    elif key == ord("s"):
        ui_state["start_requested"] = True
    elif key == ord("x"):
        ui_state["skip_requested"] = True


def build_status_lines(corner_count, valid_pose):
    pose_text = "OK" if valid_pose else "NO"
    return [
        f"ChArUco corners: {corner_count}",
        f"ChArUco pose: {pose_text}",
    ]


def append_sample(samples, out_path, metadata, sample):
    samples.append(sample)
    save_samples(out_path, samples, metadata)


def main():
    parser = argparse.ArgumentParser(description="ChArUco 手眼標定資料收集（自動化）")
    parser.add_argument("--intrinsics", default=str(DEFAULT_INTR), help="相機內參 YAML")
    parser.add_argument("--board", default=str(DEFAULT_BOARD), help="ChArUco 板 YAML")
    parser.add_argument("--out", default=str(ROOT / "samples" / "handeye_samples.json"), help="輸出樣本 JSON")
    parser.add_argument("--resume", action="store_true", help="接續既有樣本檔")
    parser.add_argument("--tool-pose-topic", default="/tool_pose", help="ROS tool pose topic")
    parser.add_argument("--set-positions-srv", default="/tm_driver/set_positions", help="ROS set_positions 服務")
    parser.add_argument("--set-event-srv", default="/tm_driver/set_event", help="ROS set_event 服務")
    parser.add_argument("--width", type=int, default=640, help="彩色影像寬度")
    parser.add_argument("--height", type=int, default=480, help="彩色影像高度")
    parser.add_argument("--fps", type=int, default=30, help="彩色影像 FPS")
    parser.add_argument("--device-serial", default=None, help="指定 D455 序號（可選）")
    parser.add_argument("--target-samples", type=int, default=50, help="目標樣本數")
    parser.add_argument("--max-attempts", type=int, default=None, help="最多嘗試姿態數，預設為目標樣本數的 4 倍")
    parser.add_argument("--min-corners", type=int, default=20, help="最低 ChArUco 角點數")
    parser.add_argument("--trans-range", type=float, default=0.12, help="相對起始姿態的 XY 位移範圍（m）")
    parser.add_argument("--z-range", type=float, default=0.09, help="相對起始姿態的 Z 位移範圍（m）")
    parser.add_argument("--rot-range-deg", type=float, default=10.0, help="若未指定各軸角度範圍，使用這個值（deg）")
    parser.add_argument("--roll-range-deg", type=float, default=None, help="Roll 變化範圍（deg）")
    parser.add_argument("--pitch-range-deg", type=float, default=None, help="Pitch 變化範圍（deg）")
    parser.add_argument("--yaw-range-deg", type=float, default=None, help="Yaw 變化範圍（deg）")
    parser.add_argument("--velocity", type=float, default=0.5, help="PTP_T 速度（m/s）")
    parser.add_argument("--acc-time-ms", type=float, default=200.0, help="加速時間（ms，送進 driver 前會轉成秒）")
    parser.add_argument("--blend", type=int, default=0, help="混合百分比（0~100）")
    parser.add_argument("--settle-pos-eps", type=float, default=0.0008, help="連續靜止判定位置閾值（m）")
    parser.add_argument("--settle-rot-eps", type=float, default=0.01, help="連續靜止判定角度閾值（rad）")
    parser.add_argument("--settle-count", type=int, default=10, help="連續穩定幀數")
    parser.add_argument("--capture-hold-count", type=int, default=5, help="穩定後連續有效偵測幀數")
    parser.add_argument("--target-pos-eps", type=float, default=0.003, help="到達目標位置容許誤差（m）")
    parser.add_argument("--target-rot-eps", type=float, default=0.05, help="到達目標角度容許誤差（rad）")
    parser.add_argument("--settle-timeout", type=float, default=10.0, help="單一姿態等待停止與拍攝超時（s）")
    parser.add_argument("--start-ready-count", type=int, default=15, help="起始姿態需連續穩定且看見角點的幀數")
    parser.add_argument("--status-period", type=float, default=1.0, help="終端機狀態輸出週期（s）")
    parser.add_argument("--post-stop-wait", type=float, default=0.5, help="手動跳過後等待停止的時間（s）")
    parser.add_argument("--xmin", type=float, default=None, help="工作區 X 最小（m）")
    parser.add_argument("--xmax", type=float, default=None, help="工作區 X 最大（m）")
    parser.add_argument("--ymin", type=float, default=None, help="工作區 Y 最小（m）")
    parser.add_argument("--ymax", type=float, default=None, help="工作區 Y 最大（m）")
    parser.add_argument("--zmin", type=float, default=None, help="工作區 Z 最小（m）")
    parser.add_argument("--zmax", type=float, default=None, help="工作區 Z 最大（m）")
    args = parser.parse_args()

    if rs is None:
        raise SystemExit("請先安裝 pyrealsense2")
    if rospy is None:
        raise SystemExit("請在 ROS 環境下執行（需 rospy、/tool_pose 與 TM ROS 服務）")
    if not hasattr(cv2, "aruco"):
        raise SystemExit("需要 opencv-contrib-python 才能使用 ArUco/ChArUco")

    args.roll_range_deg = args.rot_range_deg if args.roll_range_deg is None else args.roll_range_deg
    args.pitch_range_deg = args.rot_range_deg if args.pitch_range_deg is None else args.pitch_range_deg
    args.yaw_range_deg = args.rot_range_deg if args.yaw_range_deg is None else args.yaw_range_deg
    max_attempts = args.max_attempts if args.max_attempts is not None else max(args.target_samples * 4, args.target_samples + 10)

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

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = load_existing_samples(out_path, args.resume)
    metadata = {
        "collector": "handeye_collect.py",
        "mode": "eye_in_hand",
        "board": board_cfg,
        "intrinsics_path": str(Path(args.intrinsics)),
        "board_path": str(Path(args.board)),
        "created_at": time.time(),
    }

    latest_pose = {"msg": None}

    def pose_cb(msg: PoseStamped):
        latest_pose["msg"] = msg

    rospy.init_node("handeye_collect", anonymous=True)
    rospy.Subscriber(args.tool_pose_topic, PoseStamped, pose_cb, queue_size=1)
    rospy.wait_for_service(args.set_positions_srv)
    rospy.wait_for_service(args.set_event_srv)
    set_pos = rospy.ServiceProxy(args.set_positions_srv, SetPositions)
    set_evt = rospy.ServiceProxy(args.set_event_srv, SetEvent)

    def estimate_ptp_percent(velocity_mps):
        # tm_driver 目前會把 PTP_T 的 velocity 依 max_velocity 再換算成百分比。
        return max(0, min(100, int(100.0 * (float(velocity_mps) / math.pi))))

    def send_ptp(target_xyz, target_rpy):
        req = SetPositionsRequest()
        req.motion_type = SetPositionsRequest.PTP_T
        req.positions = [
            float(target_xyz[0]),
            float(target_xyz[1]),
            float(target_xyz[2]),
            float(target_rpy[0]),
            float(target_rpy[1]),
            float(target_rpy[2]),
        ]
        req.velocity = float(args.velocity)
        # SetPositions.srv 註解寫 ms，但目前 tm_driver 內部會再乘 1000。
        # 因此這裡先把使用者輸入的 ms 轉成秒，避免 400 ms 被送成 400000 ms。
        req.acc_time = float(args.acc_time_ms) / 1000.0
        req.blend_percentage = int(args.blend)
        req.fine_goal = True
        return set_pos(req)

    def stop_motion():
        req = SetEventRequest()
        req.func = SetEventRequest.STOP
        req.arg0 = 0
        req.arg1 = 0
        try:
            set_evt(req)
        except Exception as exc:
            print(f"送出停止命令失敗：{exc}")

    pipe = rs.pipeline()
    cfg = rs.config()
    if args.device_serial:
        cfg.enable_device(args.device_serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipe.start(cfg)

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE

    ui_state = {
        "buttons": {},
        "skip_requested": False,
        "stop_requested": False,
        "start_requested": False,
    }
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, make_mouse_callback(ui_state))

    last_console_print = [0.0]
    stats = {
        "workspace_rejects": 0,
        "motion_failures": 0,
        "timeouts": 0,
        "user_skips": 0,
        "target_miss": 0,
    }

    def show_frame(preview, corner_count, valid_pose):
        lines = build_status_lines(corner_count=corner_count, valid_pose=valid_pose)
        draw_overlay(preview, lines, ui_state)
        cv2.imshow(WINDOW_NAME, preview)
        poll_user_input(ui_state)

    def maybe_print_status(stage, attempt_idx, tool_msg, corner_count, stable_count, good_count, target_xyz, target_rpy, target_pos_err, target_rot_err):
        now = time.time()
        if now - last_console_print[0] < args.status_period:
            return
        last_console_print[0] = now

        if tool_msg is None:
            pose_text = "tool_pose: 尚未收到"
        else:
            xyz, rpy = tool_pose_to_xyz_rpy(tool_msg)
            pose_text = f"tool xyz={format_vec(xyz, 4)} rpy={format_vec(rpy, 4)}"

        target_text = ""
        if target_xyz is not None and target_rpy is not None:
            target_text = (
                f" | target xyz={format_vec(target_xyz, 4)}"
                f" rpy={format_vec(target_rpy, 4)}"
                f" err=({target_pos_err:.4f}m,{target_rot_err:.4f}rad)"
            )

        print(
            f"[{stage}] samples={len(samples)}/{args.target_samples} "
            f"attempt={attempt_idx}/{max_attempts} corners={corner_count} "
            f"stable={stable_count} good={good_count} {pose_text}{target_text}"
        )

    print("請先手動將手臂移到可穩定看見 ChArUco 板的位置。")
    print("畫面確認無誤後，按 s 才會開始自動移動。")
    print("執行中控制：按 x 略過目前動作，按 q/ESC 結束；也可滑鼠點擊視窗右上角按鈕。")
    print(
        "目前運動設定："
        f" velocity={args.velocity:.4f} m/s"
        f"（PTP_T 約 {estimate_ptp_percent(args.velocity)}%）,"
        f" acc_time={args.acc_time_ms:.1f} ms"
        f" -> 傳給 driver 的值為 {args.acc_time_ms / 1000.0:.3f} s,"
        f" blend={args.blend}%"
    )

    try:
        while not rospy.is_shutdown():
            frames = pipe.wait_for_frames()
            color_frame = frames.get_color_frame()
            color = np.asanyarray(color_frame.get_data())

            det = detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist)
            tool_msg = latest_pose["msg"]

            stage = "等待使用者開始 (按 s)"
            show_frame(det["preview"], det["corner_count"], det["valid_pose"])
            maybe_print_status(stage, 0, tool_msg, det["corner_count"], 0, 0, None, None, 0.0, 0.0)

            if ui_state["stop_requested"]:
                print("使用者要求結束，未開始收集。")
                return
            if ui_state["start_requested"]:
                ui_state["start_requested"] = False
                break

        if latest_pose["msg"] is None:
            print("等待 /tool_pose...")
            while latest_pose["msg"] is None and not rospy.is_shutdown():
                rospy.sleep(0.05)

        if rospy.is_shutdown():
            raise SystemExit("ROS 已關閉")

        home_xyz = None
        home_rpy = None
        ready_count = 0
        last_pose = None

        while not rospy.is_shutdown():
            frames = pipe.wait_for_frames()
            color_frame = frames.get_color_frame()
            color = np.asanyarray(color_frame.get_data())

            det = detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist)
            tool_msg = latest_pose["msg"]
            target_pos_err = 0.0
            target_rot_err = 0.0

            if tool_msg is not None:
                xyz, rpy = tool_pose_to_xyz_rpy(tool_msg)
                if last_pose is not None:
                    d_pos = np.linalg.norm(xyz - last_pose[0])
                    d_rot = rpy_error_norm(rpy, last_pose[1])
                    if d_pos < args.settle_pos_eps and d_rot < args.settle_rot_eps and det["corner_count"] >= args.min_corners and det["valid_pose"]:
                        ready_count += 1
                    else:
                        ready_count = 0
                last_pose = (xyz, rpy)

            stage = f"等待起始姿態穩定 ({ready_count}/{args.start_ready_count})"
            show_frame(det["preview"], det["corner_count"], det["valid_pose"])
            maybe_print_status(stage, 0, tool_msg, det["corner_count"], ready_count, 0, None, None, target_pos_err, target_rot_err)

            if ui_state["stop_requested"]:
                print("使用者要求結束，未開始收集。")
                return

            if tool_msg is not None and ready_count >= args.start_ready_count:
                home_xyz, home_rpy = tool_pose_to_xyz_rpy(tool_msg)
                print(f"起始姿態已鎖定：xyz={format_vec(home_xyz, 4)} rpy={format_vec(home_rpy, 4)}")
                break

        attempt_idx = 0
        while not rospy.is_shutdown() and len(samples) < args.target_samples and attempt_idx < max_attempts:
            ui_state["skip_requested"] = False
            attempt_idx += 1

            offset_xyz, offset_rpy = build_candidate_offset(attempt_idx - 1, args)
            target_xyz = home_xyz + offset_xyz
            target_rpy = home_rpy + offset_rpy

            if not in_workspace(target_xyz, args):
                stats["workspace_rejects"] += 1
                print(f"[略過] 姿態 {attempt_idx} 超出工作區：xyz={format_vec(target_xyz, 4)}")
                continue

            print(
                f"[移動] 姿態 {attempt_idx}/{max_attempts} -> "
                f"target xyz={format_vec(target_xyz, 4)} rpy={format_vec(target_rpy, 4)}"
            )

            try:
                resp = send_ptp(target_xyz, target_rpy)
                if hasattr(resp, "ok") and not resp.ok:
                    stats["motion_failures"] += 1
                    print(f"[失敗] 姿態 {attempt_idx} 的 set_positions 回傳 ok=False")
                    continue
            except Exception as exc:
                stats["motion_failures"] += 1
                print(f"[失敗] 姿態 {attempt_idx} 發送移動命令失敗：{exc}")
                continue

            stable_count = 0
            good_count = 0
            best_detection = None
            last_pose = None
            t_start = time.time()

            while not rospy.is_shutdown():
                frames = pipe.wait_for_frames()
                color_frame = frames.get_color_frame()
                color = np.asanyarray(color_frame.get_data())

                det = detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist)
                tool_msg = latest_pose["msg"]
                target_pos_err = float("inf")
                target_rot_err = float("inf")

                if tool_msg is not None:
                    xyz, rpy = tool_pose_to_xyz_rpy(tool_msg)
                    target_pos_err = float(np.linalg.norm(xyz - target_xyz))
                    target_rot_err = rpy_error_norm(rpy, target_rpy)

                    if last_pose is not None:
                        d_pos = np.linalg.norm(xyz - last_pose[0])
                        d_rot = rpy_error_norm(rpy, last_pose[1])
                        if d_pos < args.settle_pos_eps and d_rot < args.settle_rot_eps:
                            stable_count += 1
                        else:
                            stable_count = 0
                    last_pose = (xyz, rpy)

                    reached_target = target_pos_err <= args.target_pos_eps and target_rot_err <= args.target_rot_eps
                else:
                    reached_target = False

                if reached_target and stable_count >= args.settle_count and det["valid_pose"] and det["corner_count"] >= args.min_corners:
                    good_count += 1
                    if best_detection is None or det["corner_count"] > best_detection["corner_count"]:
                        best_detection = {
                            "rvec": det["rvec"].copy(),
                            "tvec": det["tvec"].copy(),
                            "corner_count": det["corner_count"],
                        }
                else:
                    good_count = 0
                    best_detection = None

                if reached_target and stable_count >= args.settle_count:
                    stage = "已到位，等待穩定好畫面"
                else:
                    stage = "移動中 / 等待停止"

                show_frame(det["preview"], det["corner_count"], det["valid_pose"])
                maybe_print_status(
                    stage,
                    attempt_idx,
                    tool_msg,
                    det["corner_count"],
                    stable_count,
                    good_count,
                    target_xyz,
                    target_rpy,
                    target_pos_err,
                    target_rot_err,
                )

                if ui_state["stop_requested"]:
                    print("使用者要求結束收集。")
                    stop_motion()
                    return

                if ui_state["skip_requested"]:
                    print(f"[略過] 使用者在姿態 {attempt_idx} 要求停止目前動作。")
                    stats["user_skips"] += 1
                    stop_motion()
                    time.sleep(args.post_stop_wait)
                    break

                if best_detection is not None and good_count >= args.capture_hold_count:
                    tool_msg = latest_pose["msg"]
                    if tool_msg is None:
                        print("[警告] 到位時遺失 /tool_pose，略過此姿態。")
                        break

                    xyz, rpy = tool_pose_to_xyz_rpy(tool_msg)
                    T_base_tool = pose_to_matrix(tool_msg)
                    T_cam_board = rvec_tvec_to_matrix(best_detection["rvec"], best_detection["tvec"])
                    sample = {
                        "timestamp": time.time(),
                        "sample_index": len(samples) + 1,
                        "attempt_index": attempt_idx,
                        "tool_pose": {
                            "position": [tool_msg.pose.position.x, tool_msg.pose.position.y, tool_msg.pose.position.z],
                            "quat_xyzw": [
                                tool_msg.pose.orientation.x,
                                tool_msg.pose.orientation.y,
                                tool_msg.pose.orientation.z,
                                tool_msg.pose.orientation.w,
                            ],
                            "rpy_rad": rpy.tolist(),
                            "frame_id": tool_msg.header.frame_id,
                        },
                        "target_pose": {
                            "position": target_xyz.tolist(),
                            "rpy_rad": target_rpy.tolist(),
                            "position_error_m": target_pos_err,
                            "rotation_error_rad": target_rot_err,
                        },
                        "T_base_tool": T_base_tool.reshape(-1).tolist(),
                        "board_pose_cam": {
                            "rvec": best_detection["rvec"].reshape(3).tolist(),
                            "tvec": best_detection["tvec"].reshape(3).tolist(),
                        },
                        "T_cam_board": T_cam_board.reshape(-1).tolist(),
                        "charuco_corner_count": int(best_detection["corner_count"]),
                        "board_distance_m": float(np.linalg.norm(best_detection["tvec"].reshape(3))),
                    }
                    append_sample(samples, out_path, metadata, sample)
                    print(
                        f"[完成] 已儲存樣本 {len(samples)}/{args.target_samples} "
                        f"(姿態 {attempt_idx}, corners={best_detection['corner_count']}, "
                        f"tool xyz={format_vec(xyz, 4)})"
                    )
                    break

                if time.time() - t_start > args.settle_timeout:
                    if reached_target:
                        stats["target_miss"] += 1
                    else:
                        stats["timeouts"] += 1
                    print(
                        f"[超時] 姿態 {attempt_idx} 未在 {args.settle_timeout:.1f}s 內完成收集，"
                        f"最後誤差 pos={target_pos_err:.4f}m rot={target_rot_err:.4f}rad "
                        f"corners={det['corner_count']}"
                    )
                    break

        if len(samples) >= args.target_samples:
            print(f"已達目標樣本數：{len(samples)}")
        elif attempt_idx >= max_attempts:
            print(f"已達最大嘗試次數：{max_attempts}，目前樣本數 {len(samples)}")

        print("收集結束，統計如下：")
        print(f"  樣本數：{len(samples)}")
        print(f"  使用者略過：{stats['user_skips']}")
        print(f"  工作區略過：{stats['workspace_rejects']}")
        print(f"  移動失敗：{stats['motion_failures']}")
        print(f"  超時：{stats['timeouts']}")
        print(f"  未穩定到位：{stats['target_miss']}")
        print(f"  輸出檔案：{out_path}")

    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
