#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 05C: hinted automatic ceiling/small high-noise cleanup.

Purpose
-------
After the user marks a few representative ceiling_remove regions in 05a,
this script automatically labels remaining tiny high sparse components as
ceiling_remove. It is intentionally conservative:
- protected_object, dynamic_remove, manual_remove and manual_floor_hint are never overwritten
- large components are not auto-removed
- points close to the calibrated twin boundary can be protected to avoid deleting wall/door tops

Inputs
------
output/03_aligned_scene/vslam_aligned_dt_points.npz
output/05_user_annotation/semantic_user_annotations.npz
output/04_geometry_filter/static_geometry_prior.npz

Outputs
-------
output/05_user_annotation/semantic_user_annotations_ceiling_refined.npz
output/05_user_annotation/ceiling_noise_cleanup_report.csv
output/05_user_annotation/ceiling_noise_cleanup_preview.png
output/05_user_annotation/ceiling_noise_cleanup_labels.ply
"""
from __future__ import annotations

import argparse
import os
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from scene_semiauto_common import (
    LABELS, LABEL_IDS, ensure_dir, load_geometry_prior, load_npz_xyzrgb,
    make_label_colors, random_downsample_indices, save_npz_xyzrgb,
    save_ply_xyzrgb, save_stats_csv,
)


DO_NOT_OVERWRITE = np.array([
    LABEL_IDS["protected_object"],
    LABEL_IDS["dynamic_remove"],
    LABEL_IDS["manual_remove"],
    LABEL_IDS["manual_floor_hint"],
], dtype=np.int16)


def connected_components_radius(points: np.ndarray, radius: float, max_points: int | None = None):
    """Find radius-connected components over a candidate point set.

    This implementation is intended for high sparse candidate points, not the
    full point cloud. It caps giant components by early continuation.
    """
    n = len(points)
    if n == 0:
        return []
    tree = cKDTree(points)
    visited = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            neigh = tree.query_ball_point(points[u], r=radius)
            for v in neigh:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(np.asarray(comp, dtype=np.int64))
    return comps


def estimate_ceiling_band(z: np.ndarray, labels: np.ndarray, args):
    ceiling = labels == LABEL_IDS["ceiling_remove"]
    valid = np.isfinite(z)
    global_floor = float(np.percentile(z[valid], args.global_floor_percentile))
    global_high = float(np.percentile(z[valid], args.global_high_percentile))
    if np.sum(ceiling) >= args.min_hint_points:
        cz = z[ceiling]
        low = float(np.percentile(cz, args.hint_low_percentile) - args.z_margin)
        high = float(np.percentile(cz, args.hint_high_percentile) + args.z_margin)
        source = "user_ceiling_hints"
    else:
        # No hint: do not aggressively infer ceiling. Only take the very high tail.
        low = max(global_high, global_floor + args.min_height_above_floor)
        high = float(np.max(z[valid]) + args.z_margin)
        source = "auto_high_tail_no_hint"
    low = max(low, global_floor + args.min_height_above_floor)
    return low, high, global_floor, source


def make_preview_png(xyz, old_labels, new_labels, out_path, max_points=120000):
    import matplotlib.pyplot as plt
    idx = random_downsample_indices(len(xyz), max_points, seed=205)
    added = (old_labels != LABEL_IDS["ceiling_remove"]) & (new_labels == LABEL_IDS["ceiling_remove"])
    colors = make_label_colors(new_labels[idx]).astype(float) / 255.0
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=150)
    axes[0].scatter(xyz[idx, 0], xyz[idx, 1], c=xyz[idx, 2], s=0.35, cmap="viridis")
    axes[0].set_title("Input annotation / height")
    axes[1].scatter(xyz[idx, 0], xyz[idx, 1], c=colors, s=0.35)
    axes[1].set_title("After ceiling cleanup labels")
    add_idx = np.where(added)[0]
    if add_idx.size:
        add_idx = add_idx[random_downsample_indices(add_idx.size, min(add_idx.size, 20000), seed=206)]
        axes[1].scatter(xyz[add_idx, 0], xyz[add_idx, 1], c="magenta", s=1.0, alpha=0.9, label="auto-added ceiling_remove")
        axes[1].legend(markerscale=4)
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene_npz", default="output/03_aligned_scene/vslam_aligned_dt_points.npz")
    p.add_argument("--annotation_npz", default="output/05_user_annotation/semantic_user_annotations.npz")
    p.add_argument("--geometry_npz", default="output/04_geometry_filter/static_geometry_prior.npz")
    p.add_argument("--out_dir", default="output/05_user_annotation")

    p.add_argument("--min_hint_points", type=int, default=30)
    p.add_argument("--global_floor_percentile", type=float, default=10.0)
    p.add_argument("--global_high_percentile", type=float, default=93.0)
    p.add_argument("--hint_low_percentile", type=float, default=3.0)
    p.add_argument("--hint_high_percentile", type=float, default=97.0)
    p.add_argument("--z_margin", type=float, default=0.18)
    p.add_argument("--min_height_above_floor", type=float, default=1.20)

    p.add_argument("--component_radius", type=float, default=0.16)
    p.add_argument("--max_auto_component_points", type=int, default=180)
    p.add_argument("--max_auto_component_diameter", type=float, default=0.75)
    p.add_argument("--boundary_protect_dist", type=float, default=0.16)
    p.add_argument("--disable_boundary_protection", action="store_true")
    p.add_argument("--max_ply_points", type=int, default=250000)
    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.out_dir)
    xyz, colors, _ = load_npz_xyzrgb(args.scene_npz)
    ann = np.load(args.annotation_npz, allow_pickle=True)
    if "user_labels" not in ann.files:
        raise KeyError(f"Missing user_labels in {args.annotation_npz}; keys={ann.files}")
    labels = ann["user_labels"].astype(np.int16).copy()
    if len(labels) != len(xyz):
        raise ValueError(f"annotation length {len(labels)} != point cloud length {len(xyz)}")

    old_labels = labels.copy()
    z_low, z_high, global_floor, band_source = estimate_ceiling_band(xyz[:, 2], labels, args)

    overwrite_forbidden = np.isin(labels, DO_NOT_OVERWRITE)
    unlabeled_or_ceiling = (labels == LABEL_IDS["unlabeled"]) | (labels == LABEL_IDS["ceiling_remove"])
    cand = unlabeled_or_ceiling & (~overwrite_forbidden) & (xyz[:, 2] >= z_low) & (xyz[:, 2] <= z_high)

    # Protect high points very close to reference walls/columns unless disabled.
    n_boundary_protected = 0
    if not args.disable_boundary_protection:
        prior = load_geometry_prior(args.geometry_npz)
        btree = cKDTree(prior["boundary_xy"])
        cand_idx_tmp = np.where(cand)[0]
        if cand_idx_tmp.size:
            d_boundary, _ = btree.query(xyz[cand_idx_tmp, :2], k=1)
            protect = d_boundary < args.boundary_protect_dist
            n_boundary_protected = int(np.sum(protect))
            cand[cand_idx_tmp[protect]] = False

    cand_idx = np.where(cand)[0]
    added = np.zeros(len(xyz), dtype=bool)
    comp_rows = []
    if cand_idx.size:
        comps = connected_components_radius(xyz[cand_idx], args.component_radius)
        for ci, comp_local in enumerate(comps):
            ids = cand_idx[comp_local]
            pts = xyz[ids]
            bbox = np.ptp(pts, axis=0)
            diameter_xy = float(np.linalg.norm(bbox[:2]))
            diameter_3d = float(np.linalg.norm(bbox))
            size = int(len(ids))
            should_add = (size <= args.max_auto_component_points) and (diameter_3d <= args.max_auto_component_diameter)
            # Already user-marked ceiling large components remain ceiling_remove, but are not counted as auto-added.
            if should_add:
                newly = labels[ids] == LABEL_IDS["unlabeled"]
                labels[ids[newly]] = LABEL_IDS["ceiling_remove"]
                added[ids[newly]] = True
            comp_rows.append({
                "component_id": ci,
                "points": size,
                "diameter_xy_m": diameter_xy,
                "diameter_3d_m": diameter_3d,
                "z_min": float(np.min(pts[:, 2])),
                "z_max": float(np.max(pts[:, 2])),
                "auto_added": int(should_add),
            })

    out_npz = os.path.join(args.out_dir, "semantic_user_annotations_ceiling_refined.npz")
    save_npz_xyzrgb(
        out_npz, xyz, colors,
        user_labels=labels,
        original_user_labels=old_labels,
        ceiling_auto_added=added,
        ceiling_band=np.array([z_low, z_high], dtype=np.float32),
        global_floor=np.array([global_floor], dtype=np.float32),
    )
    label_colors = make_label_colors(labels)
    ply_idx = random_downsample_indices(len(xyz), args.max_ply_points, seed=207)
    save_ply_xyzrgb(os.path.join(args.out_dir, "ceiling_noise_cleanup_labels.ply"), xyz[ply_idx], label_colors[ply_idx])
    make_preview_png(xyz, old_labels, labels, os.path.join(args.out_dir, "ceiling_noise_cleanup_preview.png"))

    rows = [
        {"metric": "input_points", "value": int(len(xyz))},
        {"metric": "ceiling_hint_points_before", "value": int(np.sum(old_labels == LABEL_IDS["ceiling_remove"]))},
        {"metric": "ceiling_points_after", "value": int(np.sum(labels == LABEL_IDS["ceiling_remove"]))},
        {"metric": "auto_added_ceiling_points", "value": int(np.sum(added))},
        {"metric": "candidate_high_points", "value": int(cand_idx.size)},
        {"metric": "z_low", "value": float(z_low)},
        {"metric": "z_high", "value": float(z_high)},
        {"metric": "global_floor", "value": float(global_floor)},
        {"metric": "band_source", "value": band_source},
        {"metric": "boundary_protected_candidates", "value": int(n_boundary_protected)},
        {"metric": "component_count", "value": int(len(comp_rows))},
    ]
    save_stats_csv(os.path.join(args.out_dir, "ceiling_noise_cleanup_report.csv"), rows)
    if comp_rows:
        save_stats_csv(os.path.join(args.out_dir, "ceiling_noise_cleanup_components.csv"), comp_rows)

    print("Saved:", out_npz)
    print("Auto-added ceiling_remove points:", int(np.sum(added)))
    print("Ceiling band:", z_low, z_high, "source:", band_source)


if __name__ == "__main__":
    main()
