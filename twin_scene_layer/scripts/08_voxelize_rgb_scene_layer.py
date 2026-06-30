#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Voxelize corrected RGB scene layer.

Input is the corrected output from 07. Output is a lightweight RGB/semantic scene layer.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from scene_layer_export_common import (
    ensure_dir, load_point_layer, write_ply_xyzrgb, label_to_colors,
    write_csv_dict, write_json, label_count_dict, DEFAULT_LABEL_NAMES
)


def majority_label(labels: np.ndarray, inv: np.ndarray, n_vox: int) -> np.ndarray:
    out = np.zeros(n_vox, dtype=np.int32)
    for i in range(n_vox):
        lab = labels[inv == i]
        if len(lab) == 0:
            continue
        vals, counts = np.unique(lab, return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


def voxelize(xyz, colors, labels, voxel_size, min_points):
    xyz = np.asarray(xyz, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    origin = xyz.min(axis=0)
    vidx = np.floor((xyz - origin) / float(voxel_size)).astype(np.int64)
    uniq, inv, counts = np.unique(vidx, axis=0, return_inverse=True, return_counts=True)
    n = len(uniq)
    sum_xyz = np.zeros((n, 3), dtype=np.float64)
    sum_rgb = np.zeros((n, 3), dtype=np.float64)
    np.add.at(sum_xyz, inv, xyz)
    np.add.at(sum_rgb, inv, colors)
    mean_xyz = (sum_xyz / counts[:, None]).astype(np.float32)
    mean_rgb = np.clip(sum_rgb / counts[:, None], 0, 255).astype(np.uint8)
    maj_labels = majority_label(labels, inv, n)
    keep = counts >= int(min_points)
    return {
        "xyz": mean_xyz[keep],
        "colors": mean_rgb[keep],
        "labels": maj_labels[keep],
        "counts": counts[keep].astype(np.int32),
        "voxel_indices": uniq[keep],
        "voxel_origin": origin.astype(np.float32),
    }


def plot_preview(path, xyz, colors, labels, title):
    if len(xyz) == 0:
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    idx = np.arange(len(xyz))
    if len(idx) > 180000:
        rng = np.random.default_rng(11)
        idx = rng.choice(idx, 180000, replace=False)
    pts = xyz[idx]
    rgb = colors[idx] / 255.0
    labc = label_to_colors(labels[idx]) / 255.0
    sc0 = axes[0].scatter(pts[:, 0], pts[:, 1], c=rgb, s=1)
    axes[0].set_title("Voxel RGB layer")
    sc1 = axes[1].scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=1, cmap="viridis")
    axes[1].set_title("Voxel height")
    plt.colorbar(sc1, ax=axes[1], label="z (m)")
    axes[2].scatter(pts[:, 0], pts[:, 1], c=labc, s=1)
    axes[2].set_title("Voxel semantic labels")
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_npz", default="output/07_reference_correction/vslam_reference_corrected_points.npz")
    ap.add_argument("--out_dir", default="output/08_voxel_scene_layer")
    ap.add_argument("--voxel_size", type=float, default=0.05)
    ap.add_argument("--min_points", type=int, default=1)
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    layer = load_point_layer(args.input_npz)
    xyz, colors, labels = layer["xyz"], layer["colors"], layer["labels"]
    label_names = layer.get("label_names", DEFAULT_LABEL_NAMES)

    vox = voxelize(xyz, colors, labels, args.voxel_size, args.min_points)
    np.savez_compressed(
        out / "rgb_scene_layer_voxelized.npz",
        xyz=vox["xyz"], colors=vox["colors"], labels=vox["labels"], counts=vox["counts"],
        voxel_indices=vox["voxel_indices"], voxel_origin=vox["voxel_origin"], voxel_size=args.voxel_size,
        label_names=label_names,
    )
    write_ply_xyzrgb(out / "rgb_scene_layer_voxelized_rgb.ply", vox["xyz"], vox["colors"])
    write_ply_xyzrgb(out / "rgb_scene_layer_voxelized_labels.ply", vox["xyz"], label_to_colors(vox["labels"]))
    plot_preview(out / "rgb_scene_layer_voxelized_preview.png", vox["xyz"], vox["colors"], vox["labels"], "Voxelized RGB Scene Layer")

    stats = {
        "input_points": int(len(xyz)),
        "voxel_points": int(len(vox["xyz"])),
        "voxel_size_m": float(args.voxel_size),
        "min_points_per_voxel": int(args.min_points),
        "reduction_ratio": float(len(vox["xyz"]) / max(len(xyz), 1)),
        "mean_points_per_kept_voxel": float(np.mean(vox["counts"])) if len(vox["counts"]) else 0.0,
        "median_points_per_kept_voxel": float(np.median(vox["counts"])) if len(vox["counts"]) else 0.0,
        "p90_points_per_kept_voxel": float(np.percentile(vox["counts"], 90)) if len(vox["counts"]) else 0.0,
    }
    stats.update(label_count_dict(vox["labels"], label_names))
    write_csv_dict(out / "rgb_scene_layer_voxelized_stats.csv", stats)
    write_json(out / "rgb_scene_layer_voxelized_meta.json", stats)
    print(f"Saved voxelized layer to {out}")
    print(stats)


if __name__ == "__main__":
    main()
