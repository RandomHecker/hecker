#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根據 handeye_samples.json 解算手眼標定，並輸出 tool0 / TCP 與相機的相對位姿。

重點：
  - 可明確指定末端位姿來源，不再把 /tool_pose 與 tool0 混在一起。
  - 可同時對照舊方法（tool_pose）與新方法（tool0 / FK）。
  - 會輸出可視化 PNG，直接看相機相對於 tool0 的位置與姿態差異。
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = ROOT / "samples" / "handeye_samples.json"
DEFAULT_OUT = ROOT / "config" / "handeye_result.yaml"
DEFAULT_PLOT = ROOT / "config" / "handeye_frames.png"

POSE_SOURCE_KEYS = {
    "tool_pose": ["T_base_tool_pose", "T_base_tool"],
    "feedback_tool0": ["T_base_tool0_feedback"],
    "fk_tool0": ["T_base_tool0_fk"],
}

REFERENCE_FRAME_LABEL = {
    "tool_pose": "tcp",
    "feedback_tool0": "tool0",
    "fk_tool0": "tool0",
}


def matrix_from_flat(flat):
    return np.array(flat, dtype=np.float64).reshape(4, 4)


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


def make_transform(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.array(t, dtype=np.float64).reshape(3)
    return T


def rotation_error_deg(R1, R2):
    R = R1 @ R2.T
    trace = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    return math.degrees(math.acos(trace))


def transform_delta(T_ref, T_other):
    delta = invert_T(T_ref) @ T_other
    trans = float(np.linalg.norm(delta[:3, 3]))
    rot = rotation_error_deg(delta[:3, :3], np.eye(3))
    return delta, trans, rot


def average_transforms(transforms):
    if not transforms:
        raise ValueError("沒有可平均的變換矩陣")
    translations = np.array([T[:3, 3] for T in transforms], dtype=np.float64)
    rotations = Rotation.from_matrix(np.array([T[:3, :3] for T in transforms], dtype=np.float64))
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.mean(translations, axis=0)
    T[:3, :3] = rotations.mean().as_matrix()
    return T


def board_consistency_metrics(T_base_ref_list, T_ref_cam, T_cam_board_list):
    T_base_board_list = [T_base_ref @ T_ref_cam @ T_cam_board for T_base_ref, T_cam_board in zip(T_base_ref_list, T_cam_board_list)]
    board_xyz = np.array([T[:3, 3] for T in T_base_board_list], dtype=np.float64)
    mean_xyz = np.mean(board_xyz, axis=0)
    trans_err = [float(np.linalg.norm(xyz - mean_xyz)) for xyz in board_xyz]

    ref_R = T_base_board_list[0][:3, :3]
    rot_err = [rotation_error_deg(T[:3, :3], ref_R) for T in T_base_board_list]

    T_base_board_mean = np.eye(4, dtype=np.float64)
    T_base_board_mean[:3, 3] = mean_xyz
    T_base_board_mean[:3, :3] = Rotation.from_matrix(np.array([T[:3, :3] for T in T_base_board_list])).mean().as_matrix()

    return T_base_board_list, T_base_board_mean, rot_err, trans_err


def resolve_pose_matrix(sample, source):
    for key in POSE_SOURCE_KEYS[source]:
        if key in sample:
            return matrix_from_flat(sample[key]), key
    return None, None


def list_available_sources(samples):
    available = set()
    for sample in samples:
        for source in POSE_SOURCE_KEYS:
            T, _ = resolve_pose_matrix(sample, source)
            if T is not None:
                available.add(source)
    return sorted(available)


def select_pose_source(samples, requested):
    if requested != "auto":
        return requested
    for source in ["feedback_tool0", "fk_tool0", "tool_pose"]:
        if source in list_available_sources(samples):
            return source
    raise ValueError("樣本中沒有任何可用的位姿來源")


def extract_handeye_inputs(samples, pose_source):
    Rg2b, tg2b = [], []
    Rt2c, tt2c = [], []
    T_base_ref_list = []
    T_cam_board_list = []
    used_samples = []

    for sample in samples:
        T_base_ref, key_used = resolve_pose_matrix(sample, pose_source)
        if T_base_ref is None:
            continue
        board_pose_cam = sample.get("board_pose_cam")
        if not board_pose_cam:
            continue

        Rg2b.append(T_base_ref[:3, :3])
        tg2b.append(T_base_ref[:3, 3].reshape(3, 1))
        T_base_ref_list.append(T_base_ref)

        R_tc, t_tc = rvec_tvec_to_RT(board_pose_cam["rvec"], board_pose_cam["tvec"])
        Rt2c.append(R_tc)
        tt2c.append(t_tc)
        T_cam_board_list.append(make_transform(R_tc, t_tc))
        used_samples.append(
            {
                "sample_index": sample.get("sample_index"),
                "pose_matrix_key": key_used,
                "available_pose_sources": sample.get("available_pose_sources", []),
            }
        )

    return {
        "Rg2b": Rg2b,
        "tg2b": tg2b,
        "Rt2c": Rt2c,
        "tt2c": tt2c,
        "T_base_ref_list": T_base_ref_list,
        "T_cam_board_list": T_cam_board_list,
        "used_samples": used_samples,
    }


def solve_handeye_for_source(samples, pose_source, method_name):
    inputs = extract_handeye_inputs(samples, pose_source)
    if len(inputs["Rg2b"]) < 10:
        raise ValueError(f"{pose_source} 可用樣本不足，至少需要 10 筆，現在只有 {len(inputs['Rg2b'])} 筆")

    method_map = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    R_ref_cam, t_ref_cam = cv2.calibrateHandEye(
        inputs["Rg2b"],
        inputs["tg2b"],
        inputs["Rt2c"],
        inputs["tt2c"],
        method=method_map[method_name],
    )

    T_ref_cam = make_transform(R_ref_cam, t_ref_cam)
    T_cam_ref = invert_T(T_ref_cam)
    _, T_base_board_mean, rot_err, trans_err = board_consistency_metrics(
        inputs["T_base_ref_list"],
        T_ref_cam,
        inputs["T_cam_board_list"],
    )

    return {
        "pose_source": pose_source,
        "reference_frame": REFERENCE_FRAME_LABEL[pose_source],
        "sample_count": len(inputs["Rg2b"]),
        "T_ref_cam": T_ref_cam,
        "T_cam_ref": T_cam_ref,
        "T_base_board_mean": T_base_board_mean,
        "residuals": {
            "board_consistency_rotation_deg_mean": float(np.mean(rot_err)),
            "board_consistency_rotation_deg_max": float(np.max(rot_err)),
            "board_consistency_translation_m_mean": float(np.mean(trans_err)),
            "board_consistency_translation_m_max": float(np.max(trans_err)),
        },
        "used_samples": inputs["used_samples"],
    }


def collect_bridge_transforms(samples, target_source, source_to_convert):
    bridges = []
    for sample in samples:
        T_base_target, _ = resolve_pose_matrix(sample, target_source)
        T_base_source, _ = resolve_pose_matrix(sample, source_to_convert)
        if T_base_target is None or T_base_source is None:
            continue
        bridges.append(invert_T(T_base_target) @ T_base_source)
    return bridges


def bridge_summary(bridges):
    T_mean = average_transforms(bridges)
    trans_err = []
    rot_err = []
    for T in bridges:
        _, trans, rot = transform_delta(T_mean, T)
        trans_err.append(trans)
        rot_err.append(rot)
    return {
        "count": len(bridges),
        "T_mean": T_mean,
        "translation_m_mean": float(np.mean(trans_err)) if trans_err else None,
        "translation_m_max": float(np.max(trans_err)) if trans_err else None,
        "rotation_deg_mean": float(np.mean(rot_err)) if rot_err else None,
        "rotation_deg_max": float(np.max(rot_err)) if rot_err else None,
    }


def summarize_source_delta(samples, source_a, source_b):
    deltas = []
    for sample in samples:
        T_a, _ = resolve_pose_matrix(sample, source_a)
        T_b, _ = resolve_pose_matrix(sample, source_b)
        if T_a is None or T_b is None:
            continue
        _, trans, rot = transform_delta(T_a, T_b)
        deltas.append((trans, rot))
    if not deltas:
        return None
    trans = [d[0] for d in deltas]
    rot = [d[1] for d in deltas]
    return {
        "count": len(deltas),
        "translation_m_mean": float(np.mean(trans)),
        "translation_m_max": float(np.max(trans)),
        "rotation_deg_mean": float(np.mean(rot)),
        "rotation_deg_max": float(np.max(rot)),
    }


def convert_solution_to_target_frame(samples, solution, canonical_source):
    if solution["pose_source"] == canonical_source:
        return solution["T_ref_cam"], None

    bridges = collect_bridge_transforms(samples, canonical_source, solution["pose_source"])
    if len(bridges) < 3:
        return None, {
            "reason": f"無法把 {solution['pose_source']} 轉到 {canonical_source}，共同樣本不足（{len(bridges)} 筆）"
        }

    summary = bridge_summary(bridges)
    T_target_source = summary["T_mean"]
    T_target_cam = T_target_source @ solution["T_ref_cam"]
    return T_target_cam, summary


def draw_frame(ax, T, label, axis_len, linestyle="-", alpha=1.0, linewidth=2.0):
    origin = T[:3, 3]
    colors = ["#d62728", "#2ca02c", "#1f77b4"]
    for axis_idx, color in enumerate(colors):
        end = origin + T[:3, :3][:, axis_idx] * axis_len
        ax.plot(
            [origin[0], end[0]],
            [origin[1], end[1]],
            [origin[2], end[2]],
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=linewidth,
        )
    ax.text(origin[0], origin[1], origin[2], label, fontsize=10)


def set_axes_equal(ax, points):
    pts = np.array(points, dtype=np.float64)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) * 0.5
    radius = max(np.max(maxs - mins) * 0.6, 0.05)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def create_visualization(plot_path, base_label, primary_label, T_primary, compare_label=None, T_compare=None, delta_text=None):
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    axis_len = max(0.03, float(np.linalg.norm(T_primary[:3, 3])) * 0.35)

    draw_frame(ax, np.eye(4), base_label, axis_len, linewidth=2.6)
    draw_frame(ax, T_primary, primary_label, axis_len, linewidth=2.6)
    points = [np.zeros(3), T_primary[:3, 3]]

    if T_compare is not None:
        draw_frame(ax, T_compare, compare_label, axis_len, linestyle="--", alpha=0.8, linewidth=2.0)
        points.append(T_compare[:3, 3])

    ax.scatter([0.0], [0.0], [0.0], c="k", s=25)
    ax.scatter([T_primary[0, 3]], [T_primary[1, 3]], [T_primary[2, 3]], c="#9467bd", s=40)
    if T_compare is not None:
        ax.scatter([T_compare[0, 3]], [T_compare[1, 3]], [T_compare[2, 3]], c="#ff7f0e", s=35)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"Relative pose: {base_label} vs camera")
    set_axes_equal(ax, points)

    if delta_text:
        fig.text(0.02, 0.02, delta_text, fontsize=10)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    return plot_path


def main():
    parser = argparse.ArgumentParser(description="手眼標定解算")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES), help="樣本 JSON")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="輸出 YAML")
    parser.add_argument("--plot", default=str(DEFAULT_PLOT), help="輸出可視化 PNG")
    parser.add_argument("--mode", default="eye_in_hand", choices=["eye_in_hand"], help="標定模式")
    parser.add_argument("--pose-source", default="auto", choices=["auto", "tool_pose", "feedback_tool0", "fk_tool0"], help="解算使用的末端位姿來源")
    parser.add_argument("--compare-source", default="tool_pose", choices=["none", "tool_pose", "feedback_tool0", "fk_tool0"], help="用來對照的第二組末端位姿來源")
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

    available_sources = list_available_sources(samples)
    if not available_sources:
        raise SystemExit("樣本內找不到任何末端位姿來源")

    pose_source = select_pose_source(samples, args.pose_source)
    if pose_source not in available_sources:
        raise SystemExit(f"指定的 pose source 不存在：{pose_source}，目前可用：{available_sources}")

    primary = solve_handeye_for_source(samples, pose_source, args.method)

    canonical_source = "feedback_tool0" if "feedback_tool0" in available_sources else ("fk_tool0" if "fk_tool0" in available_sources else pose_source)
    T_tool0_cam_primary, primary_bridge = convert_solution_to_target_frame(samples, primary, canonical_source)
    if T_tool0_cam_primary is None:
        raise SystemExit(primary_bridge["reason"])

    compare = None
    compare_visual = None
    compare_bridge = None
    solution_delta = None
    compare_source = args.compare_source
    if compare_source != "none" and compare_source != pose_source and compare_source in available_sources:
        compare = solve_handeye_for_source(samples, compare_source, args.method)
        compare_visual, compare_bridge = convert_solution_to_target_frame(samples, compare, canonical_source)
        if compare_visual is not None:
            _, trans, rot = transform_delta(T_tool0_cam_primary, compare_visual)
            solution_delta = {"translation_m": trans, "rotation_deg": rot}

    canonical_frame_label = REFERENCE_FRAME_LABEL[canonical_source]
    delta_text = (
        f"Primary: {pose_source} -> {canonical_frame_label}<-cam = "
        f"[{T_tool0_cam_primary[0,3]:.4f}, {T_tool0_cam_primary[1,3]:.4f}, {T_tool0_cam_primary[2,3]:.4f}] m"
    )
    if solution_delta is not None:
        delta_text += (
            f"\nDelta vs {compare_source}: {solution_delta['translation_m']*1000.0:.2f} mm, "
            f"{solution_delta['rotation_deg']:.3f} deg"
        )

    plot_path = create_visualization(
        plot_path=args.plot,
        base_label=canonical_frame_label,
        primary_label=f"{pose_source} -> cam",
        T_primary=T_tool0_cam_primary,
        compare_label=(f"{compare_source} -> cam" if compare_visual is not None else None),
        T_compare=compare_visual,
        delta_text=delta_text,
    )

    source_delta_summary = {}
    for source_a in available_sources:
        for source_b in available_sources:
            if source_a >= source_b:
                continue
            summary = summarize_source_delta(samples, source_a, source_b)
            if summary is not None:
                source_delta_summary[f"{source_a}_vs_{source_b}"] = summary

    out = {
        "mode": args.mode,
        "method": args.method,
        "pose_source": pose_source,
        "available_pose_sources": available_sources,
        "canonical_tool0_source": canonical_source,
        "canonical_frame": canonical_frame_label,
        "reference_frame": primary["reference_frame"],
        "sample_count_used": primary["sample_count"],
        "T_reference_camera": primary["T_ref_cam"].reshape(-1).tolist(),
        "T_camera_reference": primary["T_cam_ref"].reshape(-1).tolist(),
        "T_base_board_mean": primary["T_base_board_mean"].reshape(-1).tolist(),
        "T_canonical_camera": T_tool0_cam_primary.reshape(-1).tolist(),
        "T_camera_canonical": invert_T(T_tool0_cam_primary).reshape(-1).tolist(),
        "frame_notes": {
            "T_reference_camera": f"{primary['reference_frame']} <- camera（由 {pose_source} 解出）",
            "T_canonical_camera": f"{canonical_frame_label} <- camera（若主要解不是 {canonical_frame_label}，會先用共同樣本做 frame 轉換）",
            "T_base_board_mean": "base <- board（由所有樣本回推的平均值）",
        },
        "residuals": primary["residuals"],
        "source_delta_summary": source_delta_summary,
        "visualization": {
            "plot_path": str(plot_path),
            "primary_label": pose_source,
        },
    }

    if canonical_frame_label == "tool0":
        out["T_tool0_camera"] = out["T_canonical_camera"]
        out["T_camera_tool0"] = out["T_camera_canonical"]

    if primary_bridge is not None:
        out["tool0_bridge_for_primary"] = {
            "from_source": pose_source,
            "to_source": canonical_source,
            "sample_count": primary_bridge["count"],
            "T_mean": primary_bridge["T_mean"].reshape(-1).tolist(),
            "translation_m_mean": primary_bridge["translation_m_mean"],
            "translation_m_max": primary_bridge["translation_m_max"],
            "rotation_deg_mean": primary_bridge["rotation_deg_mean"],
            "rotation_deg_max": primary_bridge["rotation_deg_max"],
        }

    if compare is not None:
        out["compare_solution"] = {
            "pose_source": compare_source,
            "sample_count_used": compare["sample_count"],
            "T_reference_camera": compare["T_ref_cam"].reshape(-1).tolist(),
            "residuals": compare["residuals"],
        }
        if compare_bridge is not None:
            out["compare_solution"]["tool0_bridge"] = {
                "from_source": compare_source,
                "to_source": canonical_source,
                "sample_count": compare_bridge["count"],
                "T_mean": compare_bridge["T_mean"].reshape(-1).tolist(),
                "translation_m_mean": compare_bridge["translation_m_mean"],
                "translation_m_max": compare_bridge["translation_m_max"],
                "rotation_deg_mean": compare_bridge["rotation_deg_mean"],
                "rotation_deg_max": compare_bridge["rotation_deg_max"],
            }
        if compare_visual is not None:
            out["compare_solution"]["T_tool0_camera"] = compare_visual.reshape(-1).tolist()
        if solution_delta is not None:
            out["compare_solution"]["delta_vs_primary"] = solution_delta

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)

    print(f"已輸出：{out_path}")
    print(f"可視化：{plot_path}")
    print(f"主要位姿來源：{pose_source}（tool0 轉換基準：{canonical_source}）")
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
    print(
        "{} <- camera 平移 (m) = [{:.4f}, {:.4f}, {:.4f}]".format(
            canonical_frame_label,
            T_tool0_cam_primary[0, 3],
            T_tool0_cam_primary[1, 3],
            T_tool0_cam_primary[2, 3],
        )
    )
    if solution_delta is not None:
        print(
            f"與 {compare_source} 解的差距：平移 {solution_delta['translation_m']*1000.0:.2f} mm，"
            f"旋轉 {solution_delta['rotation_deg']:.3f} deg"
        )


if __name__ == "__main__":
    main()
