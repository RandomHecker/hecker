#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
用 handeye_samples_fk.json 解算 eye-in-hand 手眼標定。
主資料來源：
  T_base_tool_fk  (由 /joint_states + FK 得到)
  T_cam_board     (由 ChArUco 得到)

同時輸出：
1. 最佳方法的 T_tool0_cam
2. 各方法 residual 比較
3. cam 相對 tool0 的 3D 圖
4. /tool_pose 與 FK 的差異統計/圖
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = ROOT / "samples" / "handeye_samples_fk.json"
DEFAULT_OUT_DIR = ROOT / "config" / "handeye_fk_result"


def matrix_from_flat(flat):
    return np.array(flat, dtype=np.float64).reshape(4, 4)


def invert_T(T):
    Rm = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = Rm.T
    Ti[:3, 3] = -Rm.T @ t
    return Ti


def make_transform(Rm, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(Rm, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def rotation_error_deg(R1, R2):
    dR = R1.T @ R2
    rot = R.from_matrix(dR)
    return float(np.rad2deg(rot.magnitude()))


def average_transforms(T_list):
    ts = np.array([T[:3, 3] for T in T_list], dtype=np.float64)
    Rs = R.from_matrix(np.array([T[:3, :3] for T in T_list], dtype=np.float64))
    Tm = np.eye(4, dtype=np.float64)
    Tm[:3, 3] = ts.mean(axis=0)
    Tm[:3, :3] = Rs.mean().as_matrix()
    return Tm


def board_consistency_metrics(T_base_tool_list, T_tool_cam, T_cam_board_list):
    T_base_board_list = [
        T_base_tool @ T_tool_cam @ T_cam_board
        for T_base_tool, T_cam_board in zip(T_base_tool_list, T_cam_board_list)
    ]

    T_base_board_mean = average_transforms(T_base_board_list)

    trans_err = []
    rot_err = []
    for T in T_base_board_list:
        trans_err.append(float(np.linalg.norm(T[:3, 3] - T_base_board_mean[:3, 3])))
        rot_err.append(rotation_error_deg(T_base_board_mean[:3, :3], T[:3, :3]))

    return T_base_board_list, T_base_board_mean, rot_err, trans_err


def compare_pose_sources(samples):
    trans_mm = []
    rot_deg = []
    idxs = []

    for s in samples:
        if "T_base_tool_pose" not in s:
            continue
        T_fk = matrix_from_flat(s["T_base_tool_fk"])
        T_pose = matrix_from_flat(s["T_base_tool_pose"])

        idxs.append(int(s["sample_index"]))
        trans_mm.append(float(np.linalg.norm(T_fk[:3, 3] - T_pose[:3, 3]) * 1000.0))
        rot_deg.append(rotation_error_deg(T_fk[:3, :3], T_pose[:3, :3]))

    return idxs, trans_mm, rot_deg


def draw_frame(ax, T, label, axis_len=0.04, linewidth=2.0, alpha=1.0):
    o = T[:3, 3]
    Rm = T[:3, :3]
    x = o + axis_len * Rm[:, 0]
    y = o + axis_len * Rm[:, 1]
    z = o + axis_len * Rm[:, 2]

    ax.plot([o[0], x[0]], [o[1], x[1]], [o[2], x[2]], linewidth=linewidth, alpha=alpha)
    ax.plot([o[0], y[0]], [o[1], y[1]], [o[2], y[2]], linewidth=linewidth, alpha=alpha)
    ax.plot([o[0], z[0]], [o[1], z[1]], [o[2], z[2]], linewidth=linewidth, alpha=alpha)
    ax.text(o[0], o[1], o[2], label)


def set_axes_equal(ax):
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()], dtype=np.float64)
    spans = limits[:, 1] - limits[:, 0]
    centers = np.mean(limits, axis=1)
    radius = 0.5 * max(spans)
    ax.set_xlim3d([centers[0] - radius, centers[0] + radius])
    ax.set_ylim3d([centers[1] - radius, centers[1] + radius])
    ax.set_zlim3d([centers[2] - radius, centers[2] + radius])


def plot_cam_vs_tool(method_results, best_method, out_png):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    T_tool = np.eye(4)
    draw_frame(ax, T_tool, "tool0", axis_len=0.03, linewidth=3.0)

    for name, res in method_results.items():
        if not res["success"]:
            continue
        T_tool_cam = np.array(res["T_tool_cam"], dtype=np.float64)
        alpha = 1.0 if name == best_method else 0.35
        lw = 3.0 if name == best_method else 1.5
        draw_frame(ax, T_tool_cam, f"cam:{name}", axis_len=0.03, linewidth=lw, alpha=alpha)

    T_best = np.array(method_results[best_method]["T_tool_cam"], dtype=np.float64)
    p = T_best[:3, 3] * 1000.0
    ax.set_title(
        f"Camera frame relative to tool0 (best={best_method})\n"
        f"xyz = [{p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}] mm"
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.grid(True)
    set_axes_equal(ax)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=200)
    plt.close(fig)


def plot_method_residuals(method_results, out_png):
    valid = [(k, v) for k, v in method_results.items() if v["success"]]
    names = [k for k, _ in valid]
    trans_mean = [v["translation_residual_m_mean"] * 1000.0 for _, v in valid]
    trans_max = [v["translation_residual_m_max"] * 1000.0 for _, v in valid]
    rot_mean = [v["rotation_residual_deg_mean"] for _, v in valid]
    rot_max = [v["rotation_residual_deg_max"] for _, v in valid]

    x = np.arange(len(names))
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    axs[0].bar(x - 0.18, trans_mean, width=0.36, label="mean")
    axs[0].bar(x + 0.18, trans_max, width=0.36, label="max")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(names, rotation=15)
    axs[0].set_ylabel("mm")
    axs[0].set_title("Board consistency residual (translation)")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    axs[1].bar(x - 0.18, rot_mean, width=0.36, label="mean")
    axs[1].bar(x + 0.18, rot_max, width=0.36, label="max")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(names, rotation=15)
    axs[1].set_ylabel("deg")
    axs[1].set_title("Board consistency residual (rotation)")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=200)
    plt.close(fig)


def plot_fk_vs_toolpose(idxs, trans_mm, rot_deg, out_png):
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    axs[0].plot(idxs, trans_mm, marker="o")
    axs[0].set_xlabel("sample index")
    axs[0].set_ylabel("mm")
    axs[0].set_title("FK vs /tool_pose translation difference")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(idxs, rot_deg, marker="o")
    axs[1].set_xlabel("sample index")
    axs[1].set_ylabel("deg")
    axs[1].set_title("FK vs /tool_pose rotation difference")
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=200)
    plt.close(fig)


def plot_board_scatter(T_base_board_list, T_base_board_mean, out_png):
    pts = np.array([T[:3, 3] for T in T_base_board_list], dtype=np.float64)
    mean_pt = T_base_board_mean[:3, 3]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=35, label="samples")
    ax.scatter([mean_pt[0]], [mean_pt[1]], [mean_pt[2]], s=90, label="mean")
    ax.set_title("Estimated board origin in base")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.grid(True)
    ax.legend()
    set_axes_equal(ax)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="手眼標定解算（joint_states + FK 版）")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    with Path(args.samples).open("r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data.get("samples", [])
    if len(samples) < args.min_samples:
        raise SystemExit(f"樣本數不足：{len(samples)} < {args.min_samples}")

    T_base_tool_list = []
    T_cam_board_list = []

    for s in samples:
        T_base_tool_list.append(matrix_from_flat(s["T_base_tool_fk"]))
        T_cam_board_list.append(matrix_from_flat(s["T_cam_board"]))

    Rg2b = [T[:3, :3] for T in T_base_tool_list]
    tg2b = [T[:3, 3].reshape(3, 1) for T in T_base_tool_list]
    Rt2c = [T[:3, :3] for T in T_cam_board_list]
    tt2c = [T[:3, 3].reshape(3, 1) for T in T_cam_board_list]

    method_map = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    method_results = {}
    for method_name, method_flag in method_map.items():
        try:
            R_tool_cam, t_tool_cam = cv2.calibrateHandEye(
                Rg2b, tg2b, Rt2c, tt2c, method=method_flag
            )
            T_tool_cam = make_transform(R_tool_cam, t_tool_cam.reshape(3))
            T_cam_tool = invert_T(T_tool_cam)

            T_base_board_list, T_base_board_mean, rot_err, trans_err = board_consistency_metrics(
                T_base_tool_list, T_tool_cam, T_cam_board_list
            )

            score = float(np.mean(trans_err) * 1000.0 + 5.0 * np.mean(rot_err))

            method_results[method_name] = {
                "success": True,
                "T_tool_cam": T_tool_cam.tolist(),
                "T_cam_tool": T_cam_tool.tolist(),
                "T_base_board_mean": T_base_board_mean.tolist(),
                "translation_residual_m_mean": float(np.mean(trans_err)),
                "translation_residual_m_max": float(np.max(trans_err)),
                "rotation_residual_deg_mean": float(np.mean(rot_err)),
                "rotation_residual_deg_max": float(np.max(rot_err)),
                "score": score,
                "T_base_board_list": [T.tolist() for T in T_base_board_list],
            }
        except Exception as e:
            method_results[method_name] = {
                "success": False,
                "error": str(e),
            }

    valid_methods = {k: v for k, v in method_results.items() if v["success"]}
    if not valid_methods:
        raise SystemExit("所有手眼方法都失敗")

    best_method = sorted(valid_methods.keys(), key=lambda k: valid_methods[k]["score"])[0]
    best = valid_methods[best_method]
    T_tool_cam = np.array(best["T_tool_cam"], dtype=np.float64)

    trans_mm = T_tool_cam[:3, 3] * 1000.0
    rot = R.from_matrix(T_tool_cam[:3, :3])
    rotvec_deg = np.rad2deg(rot.as_rotvec())
    euler_xyz_deg = rot.as_euler("xyz", degrees=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_vs_tool_png = out_dir / "cam_relative_to_tool0.png"
    method_png = out_dir / "method_residuals.png"
    board_png = out_dir / "board_scatter_best.png"

    plot_cam_vs_tool(method_results, best_method, cam_vs_tool_png)
    plot_method_residuals(method_results, method_png)
    plot_board_scatter(
        [np.array(T, dtype=np.float64) for T in best["T_base_board_list"]],
        np.array(best["T_base_board_mean"], dtype=np.float64),
        board_png,
    )

    idxs, fk_pose_trans_mm, fk_pose_rot_deg = compare_pose_sources(samples)
    fk_vs_pose_png = None
    fk_pose_stats = None
    if len(idxs) > 0:
        fk_vs_pose_png = out_dir / "fk_vs_tool_pose.png"
        plot_fk_vs_toolpose(idxs, fk_pose_trans_mm, fk_pose_rot_deg, fk_vs_pose_png)
        fk_pose_stats = {
            "sample_count": len(idxs),
            "translation_diff_mm_mean": float(np.mean(fk_pose_trans_mm)),
            "translation_diff_mm_max": float(np.max(fk_pose_trans_mm)),
            "rotation_diff_deg_mean": float(np.mean(fk_pose_rot_deg)),
            "rotation_diff_deg_max": float(np.max(fk_pose_rot_deg)),
        }

    result_yaml = {
        "mode": "eye_in_hand",
        "pose_source": "joint_states + TM5-900 FK (nominal URDF chain)",
        "best_method": best_method,
        "T_tool0_cam": best["T_tool_cam"],
        "T_cam_tool0": best["T_cam_tool"],
        "tool0_to_cam": {
            "translation_m": T_tool_cam[:3, 3].tolist(),
            "translation_mm": trans_mm.tolist(),
            "rotation_matrix": T_tool_cam[:3, :3].tolist(),
            "rotvec_deg": rotvec_deg.tolist(),
            "euler_xyz_deg": euler_xyz_deg.tolist(),
        },
        "residuals": {
            "board_consistency_translation_m_mean": best["translation_residual_m_mean"],
            "board_consistency_translation_m_max": best["translation_residual_m_max"],
            "board_consistency_rotation_deg_mean": best["rotation_residual_deg_mean"],
            "board_consistency_rotation_deg_max": best["rotation_residual_deg_max"],
        },
        "fk_vs_tool_pose": fk_pose_stats,
        "plots": {
            "cam_relative_to_tool0": str(cam_vs_tool_png),
            "method_residuals": str(method_png),
            "board_scatter_best": str(board_png),
            "fk_vs_tool_pose": str(fk_vs_pose_png) if fk_vs_pose_png else None,
        },
    }

    result_json = {
        "summary": result_yaml,
        "all_methods": method_results,
    }

    with (out_dir / "handeye_fk_result.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(result_yaml, f, allow_unicode=True, sort_keys=False)

    with (out_dir / "handeye_fk_result.json").open("w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("[完成] hand-eye (joint_states + FK)")
    print(f"最佳方法: {best_method}")
    print("cam relative to tool0 => T_tool0_cam")
    print("translation (mm): [{:.3f}, {:.3f}, {:.3f}]".format(*trans_mm.tolist()))
    print("rotvec_deg      : [{:.3f}, {:.3f}, {:.3f}]".format(*rotvec_deg.tolist()))
    print("euler_xyz_deg   : [{:.3f}, {:.3f}, {:.3f}]".format(*euler_xyz_deg.tolist()))
    print(
        "board residual translation mean/max (mm): {:.4f} / {:.4f}".format(
            best["translation_residual_m_mean"] * 1000.0,
            best["translation_residual_m_max"] * 1000.0,
        )
    )
    print(
        "board residual rotation mean/max (deg): {:.4f} / {:.4f}".format(
            best["rotation_residual_deg_mean"],
            best["rotation_residual_deg_max"],
        )
    )
    if fk_pose_stats is not None:
        print(
            "FK vs /tool_pose translation diff mean/max (mm): {:.4f} / {:.4f}".format(
                fk_pose_stats["translation_diff_mm_mean"],
                fk_pose_stats["translation_diff_mm_max"],
            )
        )
        print(
            "FK vs /tool_pose rotation diff mean/max (deg): {:.4f} / {:.4f}".format(
                fk_pose_stats["rotation_diff_deg_mean"],
                fk_pose_stats["rotation_diff_deg_max"],
            )
        )
    print(f"輸出目錄: {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()