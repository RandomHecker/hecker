#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
使用 D455 + ChArUco 收集 eye-in-hand 手眼標定資料。
新版重點：
1. 不再把 /tool_pose 當成唯一真值
2. 主資料來源改為 /joint_states + TM5-900 FK => T_base_tool0
3. 同時保留 /tool_pose，後續可比較 FK 與 driver pose 的差異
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
    from sensor_msgs.msg import JointState
    import tf.transformations as tft
    from tm_msgs.srv import SetEvent, SetEventRequest
    from tm_msgs.srv import SetPositions, SetPositionsRequest
except ImportError:
    rospy = None


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTR = ROOT / "config" / "camera_intrinsics_d455_calib.yaml"
DEFAULT_BOARD = ROOT / "config" / "charuco_board.yaml"
WINDOW_NAME = "handeye_collect_fk"

JOINT_ORDER = [
    "shoulder_1_joint",
    "shoulder_2_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rpy_error_norm(rpy_a, rpy_b):
    diff = np.array([wrap_to_pi(a - b) for a, b in zip(rpy_a, rpy_b)], dtype=np.float64)
    return float(np.linalg.norm(diff))


def format_vec(vec, digits=4):
    return ",".join(f"{float(v):.{digits}f}" for v in vec)


def pose_to_matrix(pose_msg: PoseStamped):
    q = pose_msg.pose.orientation
    t = pose_msg.pose.position
    T = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
    T[0, 3] = t.x
    T[1, 3] = t.y
    T[2, 3] = t.z
    return T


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


def make_transform(Rm, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(Rm, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def T_xyz_rpy(xyz, rpy):
    return tft.compose_matrix(
        translate=np.asarray(xyz, dtype=np.float64),
        angles=np.asarray(rpy, dtype=np.float64),
    )


def T_rot_z(theta):
    return tft.rotation_matrix(theta, (0, 0, 1))


def joint_state_to_ordered_q(msg: JointState):
    name_to_pos = dict(zip(msg.name, msg.position))
    q = []
    for n in JOINT_ORDER:
        if n not in name_to_pos:
            raise KeyError(f"/joint_states 缺少 {n}")
        q.append(float(name_to_pos[n]))
    return np.array(q, dtype=np.float64)


def fk_tm5_900_nominal(q):
    """
    根據 TM 官方 tm5-900 URDF nominal model 建立 FK 到 flange/tool0。
    你若之後有 specific kinematic values，可把這裡換成真機版參數。
    """
    q1, q2, q3, q4, q5, q6 = q

    T = np.eye(4, dtype=np.float64)

    T = T @ T_xyz_rpy([0.0, 0.0, 0.1452], [0.0, 0.0, 0.0]) @ T_rot_z(q1)
    T = T @ T_xyz_rpy([0.0, 0.0, 0.0], [-1.570796, -1.570796, 0.0]) @ T_rot_z(q2)
    T = T @ T_xyz_rpy([0.4290, 0.0, 0.0], [0.0, 0.0, 0.0]) @ T_rot_z(q3)
    T = T @ T_xyz_rpy([0.4115, 0.0, -0.1223], [0.0, 0.0, 1.570796]) @ T_rot_z(q4)
    T = T @ T_xyz_rpy([0.0, -0.1060, 0.0], [1.570796, 0.0, 0.0]) @ T_rot_z(q5)
    T = T @ T_xyz_rpy([0.0, -0.11315, 0.0], [1.570796, 0.0, 0.0]) @ T_rot_z(q6)

    # flange_fixed_joint = identity
    return T


def rvec_tvec_to_matrix(rvec, tvec):
    Rm, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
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
        "reproj_rms_px": None,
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

        if hasattr(board, "chessboardCorners"):
            board_corners = board.chessboardCorners
        else:
            board_corners = board.getChessboardCorners()

        ids_used = charuco_ids.flatten()
        obj_pts = board_corners[ids_used]
        img_pts = charuco_corners.reshape(-1, 2)
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist)
        proj = proj.reshape(-1, 2)
        err = np.linalg.norm(proj - img_pts, axis=1)
        result["reproj_rms_px"] = float(np.sqrt(np.mean(err ** 2)))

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


def main():
    parser = argparse.ArgumentParser(description="ChArUco 手眼標定資料收集（joint_states + FK 版）")
    parser.add_argument("--intrinsics", default=str(DEFAULT_INTR))
    parser.add_argument("--board", default=str(DEFAULT_BOARD))
    parser.add_argument("--out", default=str(ROOT / "samples" / "handeye_samples_fk.json"))
    parser.add_argument("--tool-pose-topic", default="/tool_pose")
    parser.add_argument("--joint-states-topic", default="/joint_states")
    parser.add_argument("--set-positions-srv", default="/tm_driver/set_positions")
    parser.add_argument("--set-event-srv", default="/tm_driver/set_event")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device-serial", default=None)
    parser.add_argument("--target-samples", type=int, default=50)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--min-corners", type=int, default=20)
    parser.add_argument("--max-board-rms-px", type=float, default=1.5)
    parser.add_argument("--trans-range", type=float, default=0.12)
    parser.add_argument("--z-range", type=float, default=0.09)
    parser.add_argument("--rot-range-deg", type=float, default=10.0)
    parser.add_argument("--roll-range-deg", type=float, default=None)
    parser.add_argument("--pitch-range-deg", type=float, default=None)
    parser.add_argument("--yaw-range-deg", type=float, default=None)
    parser.add_argument("--velocity", type=float, default=0.5)
    parser.add_argument("--acc-time-ms", type=float, default=200.0)
    parser.add_argument("--blend", type=int, default=0)
    parser.add_argument("--settle-pos-eps", type=float, default=0.0008)
    parser.add_argument("--settle-rot-eps", type=float, default=0.01)
    parser.add_argument("--settle-count", type=int, default=10)
    parser.add_argument("--capture-hold-count", type=int, default=5)
    parser.add_argument("--target-pos-eps", type=float, default=0.003)
    parser.add_argument("--target-rot-eps", type=float, default=0.05)
    parser.add_argument("--settle-timeout", type=float, default=10.0)
    parser.add_argument("--start-ready-count", type=int, default=15)
    parser.add_argument("--status-period", type=float, default=1.0)
    parser.add_argument("--post-stop-wait", type=float, default=0.5)
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument("--ymax", type=float, default=None)
    parser.add_argument("--zmin", type=float, default=None)
    parser.add_argument("--zmax", type=float, default=None)
    args = parser.parse_args()

    if rs is None:
        raise SystemExit("請先安裝 pyrealsense2")
    if rospy is None:
        raise SystemExit("請在 ROS 環境下執行（需 rospy、JointState、PoseStamped、TM ROS 服務）")
    if not hasattr(cv2, "aruco"):
        raise SystemExit("需要 opencv-contrib-python")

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

    latest_pose = {"msg": None}
    latest_joint = {"msg": None}

    def pose_cb(msg: PoseStamped):
        latest_pose["msg"] = msg

    def joint_cb(msg: JointState):
        latest_joint["msg"] = msg

    rospy.init_node("handeye_collect_fk", anonymous=True)
    rospy.Subscriber(args.tool_pose_topic, PoseStamped, pose_cb, queue_size=1)
    rospy.Subscriber(args.joint_states_topic, JointState, joint_cb, queue_size=1)
    rospy.wait_for_service(args.set_positions_srv)
    rospy.wait_for_service(args.set_event_srv)
    set_pos = rospy.ServiceProxy(args.set_positions_srv, SetPositions)
    set_evt = rospy.ServiceProxy(args.set_event_srv, SetEvent)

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
            print(f"停止命令失敗：{exc}")

    pipe = rs.pipeline()
    cfg = rs.config()
    if args.device_serial:
        cfg.enable_device(args.device_serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipe.start(cfg)

    if hasattr(cv2.aruco, "DetectorParameters_create"):
        params = cv2.aruco.DetectorParameters_create()
    else:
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
    samples = []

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

    print("請先手動將手臂移到可穩定看見 ChArUco 板的位置，確認畫面後按 s。")

    try:
        while not rospy.is_shutdown():
            frames = pipe.wait_for_frames()
            color = np.asanyarray(frames.get_color_frame().get_data())
            det = detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist)
            tool_msg = latest_pose["msg"]

            show_frame(det["preview"], det["corner_count"], det["valid_pose"])
            maybe_print_status("等待使用者開始 (按 s)", 0, tool_msg, det["corner_count"], 0, 0, None, None, 0.0, 0.0)

            if ui_state["stop_requested"]:
                print("使用者取消。")
                return
            if ui_state["start_requested"]:
                ui_state["start_requested"] = False
                break

        while latest_pose["msg"] is None and not rospy.is_shutdown():
            rospy.sleep(0.05)
        while latest_joint["msg"] is None and not rospy.is_shutdown():
            rospy.sleep(0.05)

        if rospy.is_shutdown():
            raise SystemExit("ROS 已關閉")

        home_xyz = None
        home_rpy = None
        ready_count = 0
        last_pose = None

        while not rospy.is_shutdown():
            frames = pipe.wait_for_frames()
            color = np.asanyarray(frames.get_color_frame().get_data())

            det = detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist)
            tool_msg = latest_pose["msg"]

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

            show_frame(det["preview"], det["corner_count"], det["valid_pose"])
            maybe_print_status(f"等待起始姿態穩定 ({ready_count}/{args.start_ready_count})", 0, tool_msg, det["corner_count"], ready_count, 0, None, None, 0.0, 0.0)

            if ui_state["stop_requested"]:
                print("使用者取消。")
                return

            if tool_msg is not None and ready_count >= args.start_ready_count:
                home_xyz, home_rpy = tool_pose_to_xyz_rpy(tool_msg)
                print(f"起始姿態鎖定：xyz={format_vec(home_xyz, 4)} rpy={format_vec(home_rpy, 4)}")
                break

        attempt_idx = 0
        while not rospy.is_shutdown() and len(samples) < args.target_samples and attempt_idx < max_attempts:
            ui_state["skip_requested"] = False
            attempt_idx += 1

            offset_xyz, offset_rpy = build_candidate_offset(attempt_idx - 1, args)
            target_xyz = home_xyz + offset_xyz
            target_rpy = home_rpy + offset_rpy

            if not in_workspace(target_xyz, args):
                print(f"[略過] 姿態 {attempt_idx} 超出工作區")
                continue

            print(
                f"[移動] 姿態 {attempt_idx}/{max_attempts} -> "
                f"target xyz={format_vec(target_xyz, 4)} rpy={format_vec(target_rpy, 4)}"
            )

            try:
                resp = send_ptp(target_xyz, target_rpy)
                if hasattr(resp, "ok") and not resp.ok:
                    print(f"[失敗] 姿態 {attempt_idx} set_positions 回傳 ok=False")
                    continue
            except Exception as exc:
                print(f"[失敗] 姿態 {attempt_idx} 發送移動失敗：{exc}")
                continue

            stable_count = 0
            good_count = 0
            best_detection = None
            last_pose = None
            t_start = time.time()

            while not rospy.is_shutdown():
                frames = pipe.wait_for_frames()
                color = np.asanyarray(frames.get_color_frame().get_data())
                det = detect_charuco_pose(color, dictionary, params, board, camera_matrix, dist)

                tool_msg = latest_pose["msg"]
                joint_msg = latest_joint["msg"]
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

                if (
                    reached_target
                    and stable_count >= args.settle_count
                    and det["valid_pose"]
                    and det["corner_count"] >= args.min_corners
                    and det["reproj_rms_px"] is not None
                    and det["reproj_rms_px"] <= args.max_board_rms_px
                ):
                    good_count += 1
                    if best_detection is None or det["corner_count"] > best_detection["corner_count"]:
                        best_detection = {
                            "rvec": det["rvec"].copy(),
                            "tvec": det["tvec"].copy(),
                            "corner_count": det["corner_count"],
                            "reproj_rms_px": det["reproj_rms_px"],
                        }
                else:
                    good_count = 0
                    best_detection = None

                stage = "已到位，等待穩定好畫面" if (reached_target and stable_count >= args.settle_count) else "移動中 / 等待停止"
                show_frame(det["preview"], det["corner_count"], det["valid_pose"])
                maybe_print_status(
                    stage, attempt_idx, tool_msg, det["corner_count"], stable_count, good_count,
                    target_xyz, target_rpy, target_pos_err, target_rot_err
                )

                if ui_state["stop_requested"]:
                    print("使用者要求結束收集。")
                    stop_motion()
                    return

                if ui_state["skip_requested"]:
                    print(f"[略過] 姿態 {attempt_idx}")
                    stop_motion()
                    time.sleep(args.post_stop_wait)
                    break

                if best_detection is not None and good_count >= args.capture_hold_count:
                    if joint_msg is None:
                        print("[警告] /joint_states 遺失，略過此姿態")
                        break

                    try:
                        q = joint_state_to_ordered_q(joint_msg)
                    except Exception as exc:
                        print(f"[警告] joint_states 解析失敗：{exc}")
                        break

                    T_base_tool_fk = fk_tm5_900_nominal(q)
                    T_cam_board = rvec_tvec_to_matrix(best_detection["rvec"], best_detection["tvec"])

                    sample = {
                        "timestamp": time.time(),
                        "sample_index": len(samples) + 1,
                        "attempt_index": attempt_idx,
                        "joint_states": {
                            "name": list(joint_msg.name),
                            "position": list(joint_msg.position),
                            "velocity": list(joint_msg.velocity) if joint_msg.velocity else [],
                            "effort": list(joint_msg.effort) if joint_msg.effort else [],
                        },
                        "T_base_tool_fk": T_base_tool_fk.reshape(-1).tolist(),
                        "board_pose_cam": {
                            "rvec": best_detection["rvec"].reshape(3).tolist(),
                            "tvec": best_detection["tvec"].reshape(3).tolist(),
                        },
                        "T_cam_board": T_cam_board.reshape(-1).tolist(),
                        "charuco_corner_count": int(best_detection["corner_count"]),
                        "board_reproj_rms_px": float(best_detection["reproj_rms_px"]),
                        "board_distance_m": float(np.linalg.norm(best_detection["tvec"].reshape(3))),
                        "target_pose_cmd": {
                            "position": target_xyz.tolist(),
                            "rpy_rad": target_rpy.tolist(),
                            "position_error_m": float(target_pos_err),
                            "rotation_error_rad": float(target_rot_err),
                        },
                    }

                    if tool_msg is not None:
                        T_base_tool_pose = pose_to_matrix(tool_msg)
                        xyz, rpy = tool_pose_to_xyz_rpy(tool_msg)
                        sample["tool_pose_driver"] = {
                            "position": [tool_msg.pose.position.x, tool_msg.pose.position.y, tool_msg.pose.position.z],
                            "quat_xyzw": [
                                tool_msg.pose.orientation.x,
                                tool_msg.pose.orientation.y,
                                tool_msg.pose.orientation.z,
                                tool_msg.pose.orientation.w,
                            ],
                            "rpy_rad": rpy.tolist(),
                            "frame_id": tool_msg.header.frame_id,
                        }
                        sample["T_base_tool_pose"] = T_base_tool_pose.reshape(-1).tolist()

                    samples.append(sample)
                    save_json(
                        out_path,
                        {
                            "metadata": {
                                "collector": "handeye_collect_fk.py",
                                "mode": "eye_in_hand",
                                "board": board_cfg,
                                "intrinsics_path": str(Path(args.intrinsics)),
                                "board_path": str(Path(args.board)),
                                "fk_model": "tm5-900 nominal urdf chain",
                                "created_at": time.time(),
                            },
                            "samples": samples,
                        },
                    )

                    print(
                        f"[完成] 已儲存樣本 {len(samples)}/{args.target_samples} "
                        f"(corners={best_detection['corner_count']}, board_rms={best_detection['reproj_rms_px']:.4f}px)"
                    )
                    break

                if time.time() - t_start > args.settle_timeout:
                    print(
                        f"[超時] 姿態 {attempt_idx} 未在 {args.settle_timeout:.1f}s 內完成收集，"
                        f"最後誤差 pos={target_pos_err:.4f}m rot={target_rot_err:.4f}rad "
                        f"corners={det['corner_count']}"
                    )
                    break

        print(f"收集結束。總樣本數：{len(samples)}")
        print(f"輸出：{out_path}")

    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()