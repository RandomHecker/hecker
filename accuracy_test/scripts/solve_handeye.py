#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根據 handeye_samples.json 解算手眼標定。
預設模式：eye_in_hand（相機裝在末端，標定板固定在世界）。
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = ROOT / "samples" / "handeye_samples.json"
DEFAULT_OUT = ROOT / "config" / "handeye_result.yaml"


def matrix_from_flat(flat):
    T = np.array(flat, dtype=np.float64).reshape(4, 4)
    return T


def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def rvec_tvec_to_RT(rvec, tvec):
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64).reshape(3, 1))
    t = np.array(tvec, dtype=np.float64).reshape(3, 1)
    return R, t


def rotation_error_deg(R1, R2):
    R = R1 @ R2.T
    trace = np.clip((np.trace(R) - 1) * 0.5, -1.0, 1.0)
    return math.degrees(math.acos(trace))


def make_transform(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array(t, dtype=np.float64).reshape(3)
    return T


def board_consistency_metrics(T_base_tool_list, T_gripper_cam, T_cam_board_list):
    # 以每筆樣本回推出固定標定板在 base 下的位置，檢查一致性。
    T_base_board_list = [T_base_tool @ T_gripper_cam @ T_cam_board for T_base_tool, T_cam_board in zip(T_base_tool_list, T_cam_board_list)]

    board_xyz = np.array([T[:3, 3] for T in T_base_board_list], dtype=np.float64)
    mean_xyz = np.mean(board_xyz, axis=0)
    trans_err = [float(np.linalg.norm(xyz - mean_xyz)) for xyz in board_xyz]

    ref_R = T_base_board_list[0][:3, :3]
    rot_err = [rotation_error_deg(T[:3, :3], ref_R) for T in T_base_board_list]

    T_base_board_mean = np.eye(4, dtype=np.float64)
    T_base_board_mean[:3, 3] = mean_xyz
    T_base_board_mean[:3, :3] = ref_R

    return T_base_board_list, T_base_board_mean, rot_err, trans_err


def main():
    parser = argparse.ArgumentParser(description="手眼標定解算")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES), help="樣本 JSON")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="輸出 YAML")
    parser.add_argument("--mode", default="eye_in_hand", choices=["eye_in_hand"], help="標定模式")
    parser.add_argument(
        "--method",
        default="DANIILIDIS",
        choices=["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"],
        help="OpenCV calibrateHandEye 方法",
    )
    args = parser.parse_args()

    if not hasattr(cv2, "calibrateHandEye"):
        raise SystemExit("OpenCV 不支援 calibrateHandEye")

    with Path(args.samples).open("r") as f:
        data = json.load(f)
    samples = data.get("samples", [])
    if len(samples) < 10:
        raise SystemExit("樣本數不足，建議至少 10 筆")

    Rg2b, tg2b = [], []
    Rt2c, tt2c = [], []
    T_base_tool_list = []
    T_cam_board_list = []

    for s in samples:
        T_base_tool = matrix_from_flat(s["T_base_tool"])
        # OpenCV calibrateHandEye 在 eye-in-hand 下要的是 gripper -> base。
        # 若 /tool_pose 已是 base <- tool，則可直接使用，不應再反轉。
        Rg2b.append(T_base_tool[:3, :3])
        tg2b.append(T_base_tool[:3, 3].reshape(3, 1))
        T_base_tool_list.append(T_base_tool)

        rvec = s["board_pose_cam"]["rvec"]
        tvec = s["board_pose_cam"]["tvec"]
        R_tc, t_tc = rvec_tvec_to_RT(rvec, tvec)
        Rt2c.append(R_tc)
        tt2c.append(t_tc)
        T_cam_board_list.append(make_transform(R_tc, t_tc))

    method_map = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        Rg2b,
        tg2b,
        Rt2c,
        tt2c,
        method=method_map[args.method],
    )

    # OpenCV 回傳的是 gripper <- camera。
    T_gripper_cam = make_transform(R_cam2gripper, t_cam2gripper)
    T_cam_gripper = invert_T(T_gripper_cam)
    _, T_base_board_mean, rot_err, trans_err = board_consistency_metrics(
        T_base_tool_list,
        T_gripper_cam,
        T_cam_board_list,
    )

    out = {
        "mode": args.mode,
        "method": args.method,
        "T_gripper_cam": T_gripper_cam.reshape(-1).tolist(),
        "T_cam_gripper": T_cam_gripper.reshape(-1).tolist(),
        "T_base_board_mean": T_base_board_mean.reshape(-1).tolist(),
        "frame_notes": {
            "T_base_tool": "base <- tool",
            "T_cam_board": "camera <- board",
            "T_gripper_cam": "gripper <- camera",
            "T_cam_gripper": "camera <- gripper",
            "T_base_board_mean": "base <- board（由所有樣本回推的平均值）",
        },
        "residuals": {
            "board_consistency_rotation_deg_mean": float(np.mean(rot_err)),
            "board_consistency_rotation_deg_max": float(np.max(rot_err)),
            "board_consistency_translation_m_mean": float(np.mean(trans_err)),
            "board_consistency_translation_m_max": float(np.max(trans_err)),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        yaml.safe_dump(out, f, allow_unicode=True)

    print(f"已輸出：{out_path}")
    print(
        "標定板一致性旋轉誤差 (deg) mean/max = {:.3f} / {:.3f}".format(
            out["residuals"]["board_consistency_rotation_deg_mean"],
            out["residuals"]["board_consistency_rotation_deg_max"],
        )
    )
    print(
        "標定板一致性平移誤差 (m) mean/max = {:.4f} / {:.4f}".format(
            out["residuals"]["board_consistency_translation_m_mean"],
            out["residuals"]["board_consistency_translation_m_max"],
        )
    )


if __name__ == "__main__":
    main()
