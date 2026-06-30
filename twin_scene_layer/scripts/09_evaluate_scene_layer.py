#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate corrected or voxelized scene layer against final twin geometry prior."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from scene_layer_export_common import (
    ensure_dir, load_point_layer, load_geometry_prior, write_csv_dict,
    label_count_dict, label_to_colors, write_ply_xyzrgb
)


def safe_stats(arr, prefix):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {f"{prefix}_count": 0}
    return {
        f"{prefix}_count": int(len(arr)),
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
        f"{prefix}_p95": float(np.percentile(arr, 95)),
        f"{prefix}_max": float(np.max(arr)),
    }


def plot_eval(path, xyz, labels, boundary_xy, dist_boundary):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    idx = np.arange(len(xyz))
    if len(idx) > 180000:
        rng = np.random.default_rng(22)
        idx = rng.choice(idx, 180000, replace=False)
    pts = xyz[idx]
    labc = label_to_colors(labels[idx]) / 255.0
    axes[0].scatter(pts[:, 0], pts[:, 1], c=labc, s=1)
    axes[0].scatter(boundary_xy[::max(len(boundary_xy)//50000, 1), 0], boundary_xy[::max(len(boundary_xy)//50000, 1), 1], c="k", s=0.2, alpha=0.35)
    axes[0].set_title("Labels with twin boundary")
    sc = axes[1].scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=1, cmap="viridis")
    axes[1].set_title("Corrected height")
    plt.colorbar(sc, ax=axes[1], label="z (m)")
    d = dist_boundary[idx]
    sc2 = axes[2].scatter(pts[:, 0], pts[:, 1], c=np.clip(d, 0, 1.0), s=1, cmap="magma")
    axes[2].set_title("Distance to twin boundary, clipped 1m")
    plt.colorbar(sc2, ax=axes[2], label="m")
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_npz", default="output/08_voxel_scene_layer/rgb_scene_layer_voxelized.npz")
    ap.add_argument("--geometry_npz", default="output/04_geometry_filter/static_geometry_prior.npz")
    ap.add_argument("--out_dir", default="output/09_scene_layer_evaluation")
    ap.add_argument("--floor_label", type=int, default=10)
    ap.add_argument("--wall_label", type=int, default=11)
    ap.add_argument("--column_label", type=int, default=12)
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    layer = load_point_layer(args.scene_npz)
    geom = load_geometry_prior(args.geometry_npz)
    xyz, colors, labels = layer["xyz"], layer["colors"], layer["labels"]
    label_names = layer["label_names"]
    boundary_xy = geom["boundary_xy"]
    tree = cKDTree(boundary_xy)
    dist, nn = tree.query(xyz[:, :2], k=1, workers=-1)

    floor_mask = labels == args.floor_label
    struct_mask = (labels == args.wall_label) | (labels == args.column_label)
    keep_mask = labels >= 0

    metrics = {
        "scene_points": int(len(xyz)),
        "boundary_points": int(len(boundary_xy)),
        "floor_label": int(args.floor_label),
        "wall_label": int(args.wall_label),
        "column_label": int(args.column_label),
    }
    metrics.update(label_count_dict(labels, label_names))
    metrics.update(safe_stats(np.abs(xyz[floor_mask, 2]), "floor_abs_z"))
    metrics.update(safe_stats(dist[struct_mask], "structure_xy_dist_to_boundary"))
    metrics.update(safe_stats(dist[keep_mask], "all_xy_dist_to_boundary"))
    metrics["floor_ratio_abs_z_le_0_03"] = float(np.mean(np.abs(xyz[floor_mask, 2]) <= 0.03)) if np.any(floor_mask) else 0.0
    metrics["structure_ratio_dist_le_0_10"] = float(np.mean(dist[struct_mask] <= 0.10)) if np.any(struct_mask) else 0.0
    metrics["structure_ratio_dist_le_0_20"] = float(np.mean(dist[struct_mask] <= 0.20)) if np.any(struct_mask) else 0.0

    write_csv_dict(out / "scene_layer_evaluation_metrics.csv", metrics)
    plot_eval(out / "scene_layer_evaluation_preview.png", xyz, labels, boundary_xy, dist)
    write_ply_xyzrgb(out / "scene_layer_evaluation_labels.ply", xyz, label_to_colors(labels))
    print(f"Saved evaluation to {out}")
    print(metrics)


if __name__ == "__main__":
    main()
