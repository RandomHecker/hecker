#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export final monitoring-ready scene package."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time
import numpy as np

from scene_layer_export_common import ensure_dir, load_point_layer, write_ply_xyzrgb, label_to_colors, write_json, write_csv_dict, label_count_dict


def copy_if_exists(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_npz", default="output/08_voxel_scene_layer/rgb_scene_layer_voxelized.npz")
    ap.add_argument("--corrected_npz", default="output/07_reference_correction/vslam_reference_corrected_points.npz")
    ap.add_argument("--geometry_npz", default="output/04_geometry_filter/static_geometry_prior.npz")
    ap.add_argument("--out_dir", default="output/10_monitoring_scene_export")
    ap.add_argument("--scene_name", default="vslam_rgb_scene_layer")
    ap.add_argument("--copy_corrected_full", action="store_true")
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    final_dir = ensure_dir(out / "scene_layer")
    report_dir = ensure_dir(out / "reports")

    layer = load_point_layer(args.scene_npz)
    xyz, colors, labels = layer["xyz"], layer["colors"], layer["labels"]
    label_names = layer["label_names"]

    np.savez_compressed(final_dir / "scene_layer.npz", xyz=xyz, colors=colors, labels=labels, label_names=label_names)
    write_ply_xyzrgb(final_dir / "scene_layer_rgb.ply", xyz, colors)
    write_ply_xyzrgb(final_dir / "scene_layer_labels.ply", xyz, label_to_colors(labels))

    copied = {}
    copied["voxel_stats"] = copy_if_exists(Path(args.scene_npz).parent / "rgb_scene_layer_voxelized_stats.csv", report_dir / "rgb_scene_layer_voxelized_stats.csv")
    copied["voxel_preview"] = copy_if_exists(Path(args.scene_npz).parent / "rgb_scene_layer_voxelized_preview.png", report_dir / "rgb_scene_layer_voxelized_preview.png")
    copied["correction_stats"] = copy_if_exists(Path(args.corrected_npz).parent / "reference_correction_stats.csv", report_dir / "reference_correction_stats.csv")
    copied["correction_height_preview"] = copy_if_exists(Path(args.corrected_npz).parent / "reference_correction_height_before_after.png", report_dir / "reference_correction_height_before_after.png")
    copied["correction_label_preview"] = copy_if_exists(Path(args.corrected_npz).parent / "reference_correction_label_preview.png", report_dir / "reference_correction_label_preview.png")
    copied["evaluation_metrics"] = copy_if_exists("output/09_scene_layer_evaluation/scene_layer_evaluation_metrics.csv", report_dir / "scene_layer_evaluation_metrics.csv")
    copied["evaluation_preview"] = copy_if_exists("output/09_scene_layer_evaluation/scene_layer_evaluation_preview.png", report_dir / "scene_layer_evaluation_preview.png")
    if args.copy_corrected_full:
        copied["corrected_npz"] = copy_if_exists(args.corrected_npz, final_dir / "corrected_full_points.npz")

    stats = {
        "scene_name": args.scene_name,
        "export_time_unix": time.time(),
        "scene_points": int(len(xyz)),
        "bbox_min_x": float(np.min(xyz[:, 0])) if len(xyz) else 0,
        "bbox_min_y": float(np.min(xyz[:, 1])) if len(xyz) else 0,
        "bbox_min_z": float(np.min(xyz[:, 2])) if len(xyz) else 0,
        "bbox_max_x": float(np.max(xyz[:, 0])) if len(xyz) else 0,
        "bbox_max_y": float(np.max(xyz[:, 1])) if len(xyz) else 0,
        "bbox_max_z": float(np.max(xyz[:, 2])) if len(xyz) else 0,
        "source_scene_npz": str(args.scene_npz),
        "source_corrected_npz": str(args.corrected_npz),
        "source_geometry_npz": str(args.geometry_npz),
        "copied_artifacts": copied,
    }
    stats.update(label_count_dict(labels, label_names))
    write_json(out / "scene_layer_manifest.json", stats)
    write_csv_dict(out / "scene_layer_manifest.csv", stats)

    print(f"Exported monitoring scene to {out}")
    print(f"Main files:")
    print(f"  {final_dir / 'scene_layer.npz'}")
    print(f"  {final_dir / 'scene_layer_rgb.ply'}")
    print(f"  {final_dir / 'scene_layer_labels.ply'}")
    print(f"  {out / 'scene_layer_manifest.json'}")


if __name__ == "__main__":
    main()
