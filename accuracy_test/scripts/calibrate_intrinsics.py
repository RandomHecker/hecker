#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 ChArUco 影像進行 D455 彩色內參標定，輸出 YAML 並提供驗證報告。
參考 OpenCV ChArUco 教學流程：先偵測 ArUco，再插值 ChArUco 角點。
"""

import argparse
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BOARD = ROOT / "config" / "charuco_board.yaml"


def load_yaml(path: Path):
    with path.open("r") as f:
        return yaml.safe_load(f)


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


def detect_charuco(images, board, dictionary):
    detections = []
    image_size = None
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE

    for p in images:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
        if ids is None or len(ids) == 0:
            continue
        retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, board
        )
        if retval <= 0:
            continue
        detections.append(
            {
                "path": p,
                "charuco_corners": charuco_corners,
                "charuco_ids": charuco_ids,
                "marker_count": len(ids),
            }
        )
    return detections, image_size


def calibrate_charuco(detections, board, image_size):
    all_corners = [d["charuco_corners"] for d in detections]
    all_ids = [d["charuco_ids"] for d in detections]
    ret, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners, all_ids, board, image_size, None, None
    )
    total_corners = int(sum(len(d["charuco_ids"]) for d in detections))
    return ret, K, dist, rvecs, tvecs, len(detections), total_corners


def _get_board_corners(board):
    if hasattr(board, "chessboardCorners"):
        return board.chessboardCorners
    if hasattr(board, "getChessboardCorners"):
        return board.getChessboardCorners()
    raise AttributeError("ChArUco board 無法取得 chessboard corners")


def reprojection_errors(detections, board, K, dist, rvecs, tvecs):
    per_image = []
    total_err = 0.0
    total_pts = 0
    board_corners = _get_board_corners(board)
    for i, d in enumerate(detections):
        ids = d["charuco_ids"].flatten()
        obj_pts = board_corners[ids]
        img_pts = d["charuco_corners"].reshape(-1, 2)
        proj, _ = cv2.projectPoints(obj_pts, rvecs[i], tvecs[i], K, dist)
        proj = proj.reshape(-1, 2)
        err = np.linalg.norm(proj - img_pts, axis=1)
        rms = math.sqrt(np.mean(err * err))
        per_image.append(rms)
        total_err += float(np.sum(err * err))
        total_pts += len(err)
    overall = math.sqrt(total_err / total_pts) if total_pts > 0 else float("nan")
    return overall, per_image


def estimate_poses_charuco(detections, board, K, dist):
    used = []
    rvecs = []
    tvecs = []
    for d in detections:
        retval, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
            d["charuco_corners"], d["charuco_ids"], board, K, dist, None, None
        )
        if retval > 0:
            used.append(d)
            rvecs.append(rvec)
            tvecs.append(tvec)
    return used, rvecs, tvecs


def sanity_checks(K, dist, image_size):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = image_size
    warnings = []
    if fx <= 0 or fy <= 0:
        warnings.append("fx 或 fy 非正值")
    ratio = fx / fy if fy != 0 else float("inf")
    if ratio < 0.7 or ratio > 1.3:
        warnings.append(f"fx/fy 比例偏離（{ratio:.3f}）")
    if abs(cx - w * 0.5) > 0.1 * w or abs(cy - h * 0.5) > 0.1 * h:
        warnings.append("主點偏離影像中心過大（>10%）")
    if np.any(np.abs(dist.flatten()) > 1.0):
        warnings.append("畸變係數過大（>1.0）")
    return warnings


def compare_intrinsics(K, ref_K):
    return {
        "fx_pct": (K[0, 0] - ref_K[0, 0]) / ref_K[0, 0] * 100.0,
        "fy_pct": (K[1, 1] - ref_K[1, 1]) / ref_K[1, 1] * 100.0,
        "cx_px": K[0, 2] - ref_K[0, 2],
        "cy_px": K[1, 2] - ref_K[1, 2],
    }


def main():
    parser = argparse.ArgumentParser(description="ChArUco 標定 D455 彩色內參")
    parser.add_argument("--img-dir", default="calib_charuco", help="ChArUco 影像資料夾")
    parser.add_argument("--board", default=str(DEFAULT_BOARD), help="ChArUco 板設定 YAML")
    parser.add_argument(
        "--output",
        default=str(ROOT / "config" / "camera_intrinsics_d455_calib.yaml"),
        help="輸出 YAML 路徑（不覆寫原廠內參）",
    )
    parser.add_argument(
        "--compare-intrinsics",
        default=str(ROOT / "config" / "camera_intrinsics_d455.yaml"),
        help="原廠內參 YAML，用於比較",
    )
    parser.add_argument("--val-split", type=float, default=0.2, help="驗證集比例（0~0.5）")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子（資料切分）")
    parser.add_argument("--min-images", type=int, default=15, help="最低有效影像數門檻")
    parser.add_argument("--min-corners", type=int, default=80, help="最低有效 ChArUco 角點數門檻")
    parser.add_argument("--max-rms", type=float, default=0.8, help="可接受的 RMS 上限（px）")
    parser.add_argument(
        "--report",
        default=str(ROOT / "logs" / "intrinsics_report.json"),
        help="輸出驗證報告 JSON",
    )
    parser.add_argument("--frame-id", default="d455_color_optical_frame", help="frame_id")
    parser.add_argument("--depth-scale", type=float, default=0.0010000000474974513, help="深度尺度，供後續流程記錄")
    args = parser.parse_args()

    if not hasattr(cv2, "aruco"):
        raise SystemExit("需要 opencv-contrib-python 才能使用 ArUco/ChArUco")

    img_dir = Path(args.img_dir)
    images = sorted(glob.glob(str(img_dir / "*.png")))
    if not images:
        raise SystemExit(f"找不到影像於 {img_dir}")

    board_cfg = load_yaml(Path(args.board))
    dictionary_id = getattr(cv2.aruco, board_cfg["dictionary"], None)
    if dictionary_id is None:
        raise SystemExit(f"未知字典：{board_cfg['dictionary']}")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = make_charuco_board(board_cfg, dictionary)

    detections, image_size = detect_charuco(images, board, dictionary)
    if image_size is None:
        raise SystemExit("無法取得影像尺寸")
    if len(detections) < args.min_images:
        raise SystemExit(f"有效影像不足：{len(detections)} < {args.min_images}")

    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(detections))
    rng.shuffle(idx)
    val_count = int(len(idx) * min(max(args.val_split, 0.0), 0.5))
    val_idx = idx[:val_count]
    train_idx = idx[val_count:]

    train_dets = [detections[i] for i in train_idx]
    val_dets = [detections[i] for i in val_idx]

    rms, K, dist, rvecs, tvecs, used_images, used_corners = calibrate_charuco(train_dets, board, image_size)
    if used_corners < args.min_corners:
        raise SystemExit(f"有效 ChArUco 角點太少：{used_corners} < {args.min_corners}")

    train_overall, train_per_image = reprojection_errors(train_dets, board, K, dist, rvecs, tvecs)
    val_overall = float("nan")
    val_used = 0
    if len(val_dets) > 0:
        val_used_dets, rvecs_v, tvecs_v = estimate_poses_charuco(val_dets, board, K, dist)
        val_used = len(val_used_dets)
        if val_used > 0:
            val_overall, _ = reprojection_errors(val_used_dets, board, K, dist, rvecs_v, tvecs_v)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    warnings = sanity_checks(K, dist, image_size)

    data = {
        "camera_model": "pinhole",
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "width": int(image_size[0]),
        "height": int(image_size[1]),
        "distortion_model": "plumb_bob",
        "distortion_coeffs": dist.flatten().tolist(),
        "depth_scale": float(args.depth_scale),
        "frame_id": args.frame_id,
        "rms_reprojection_error": float(rms),
        "charuco_squares_x": int(board_cfg["squares_x"]),
        "charuco_squares_y": int(board_cfg["squares_y"]),
        "charuco_square_length_m": float(board_cfg["square_length_m"]),
        "charuco_marker_length_m": float(board_cfg["marker_length_m"]),
        "charuco_dictionary": board_cfg["dictionary"],
        "image_count_used": int(used_images),
        "corner_count_used": int(used_corners),
        "validation": {
            "train_reprojection_rms": float(train_overall),
            "val_reprojection_rms": float(val_overall),
            "val_images_used": int(val_used),
            "per_image_rms_mean": float(np.mean(train_per_image)) if train_per_image else float("nan"),
            "per_image_rms_max": float(np.max(train_per_image)) if train_per_image else float("nan"),
            "warnings": warnings,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        yaml.safe_dump(data, f, allow_unicode=True)

    report = {
        "image_count_total": len(images),
        "image_count_used": int(used_images),
        "corner_count_used": int(used_corners),
        "train_reprojection_rms": float(train_overall),
        "val_reprojection_rms": float(val_overall),
        "val_images_used": int(val_used),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "distortion_coeffs": dist.flatten().tolist(),
        "warnings": warnings,
    }

    compare_path = Path(args.compare_intrinsics)
    if compare_path.exists():
        with compare_path.open("r") as f:
            ref = yaml.safe_load(f)
        ref_dist = np.array(ref.get("distortion_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
        ref_model = ref.get("distortion_model", "plumb_bob")
        if ref_model != "plumb_bob":
            report.setdefault("warnings", []).append(
                f"原廠畸變模型為 {ref_model}，與 OpenCV plumb_bob 可能不一致（僅提示）"
            )
        ref_K = np.array(
            [[ref["fx"], 0.0, ref["cx"]], [0.0, ref["fy"], ref["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        report["compare_factory"] = compare_intrinsics(K, ref_K)
        factory_eval_dets = val_dets if len(val_dets) > 0 else train_dets
        fac_used_dets, fac_rvecs, fac_tvecs = estimate_poses_charuco(factory_eval_dets, board, ref_K, ref_dist)
        if len(fac_used_dets) > 0:
            fac_rms, _ = reprojection_errors(fac_used_dets, board, ref_K, ref_dist, fac_rvecs, fac_tvecs)
            report["factory_reprojection_rms"] = float(fac_rms)
            report["factory_images_used"] = int(len(fac_used_dets))

    reasons = []
    if train_overall > args.max_rms:
        reasons.append(f"訓練 RMS {train_overall:.3f} 超過上限 {args.max_rms:.2f}")
    if not math.isnan(val_overall) and val_overall > args.max_rms:
        reasons.append(f"驗證 RMS {val_overall:.3f} 超過上限 {args.max_rms:.2f}")
    # 只把「幾何異常」納入 fail；模型不一致僅提示
    geo_warnings = [w for w in warnings if "畸變模型" not in w]
    if geo_warnings:
        reasons.append("內參合理性檢查出現幾何異常")
    report["status"] = "pass" if not reasons else "fail"
    report["reasons"] = reasons

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"標定完成，rms = {rms:.4f} px，使用影像 {used_images} 張")
    print(f"已輸出到 {out_path}")
    print(f"驗證報告：{report_path}")
    if report.get("factory_reprojection_rms") is not None:
        print("原廠內參 RMS = {:.4f} px".format(report["factory_reprojection_rms"]))
    print("驗證結果：{}".format(report["status"]))
    if report["reasons"]:
        print("原因：" + "; ".join(report["reasons"]))
    if warnings:
        print("警告：", "; ".join(warnings))
    if train_overall > args.max_rms:
        print(f"警告：訓練 RMS 超過上限 {args.max_rms:.2f} px")
    print("fx = {:.3f}, fy = {:.3f}, cx = {:.3f}, cy = {:.3f}".format(fx, fy, cx, cy))
    print("distortion_coeffs =", dist.flatten().tolist())


if __name__ == "__main__":
    main()
