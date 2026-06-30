#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_apply_reference_guided_correction_LABELMAP_WALLBASE_v6.py

Reference-guided correction after 06 local-field autolabeling.

Major fixes from GLOBALZ_STABLE_v5:
1) Robust label-id mapping. Recent 06 versions use:
     protected=1, dynamic=2, ceiling=3, manual=4,
     floor=10, wall=11, column=12, other=13
   while older 07 assumed floor=5, wall=6, column=7, other=8.
   This version reads `label_names` from the 06 npz when available and therefore
   will not miss floor/wall labels.

2) Residual floor completion. Floor-like points that are not protected/remove/
   structure are promoted to floor with more robust logic. This fixes remaining
   unflattened floor patches caused by incomplete floor_auto labeling.

3) Stable global-Z correction remains the default, but wall/column bases get a
   smooth component/grid-level base-continuity adjustment. This avoids noisy
   per-point wall waves while closing small wall-floor gaps and correcting raised
   wall outlier segments.

Inputs:
  --autolabel_npz output/06_reference_autolabel/reference_autolabel_points.npz
  --geometry_npz  output/04_geometry_filter/static_geometry_prior.npz

Outputs:
  output/07_reference_correction/vslam_reference_corrected_points.npz
  output/07_reference_correction/vslam_reference_corrected_rgb.ply
  output/07_reference_correction/vslam_reference_corrected_labels.ply
  output/07_reference_correction/reference_correction_height_before_after.png
  output/07_reference_correction/reference_correction_label_preview.png
  output/07_reference_correction/reference_correction_stats.csv
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None


CANONICAL_NAMES = [
    "unlabeled",
    "protected_object",
    "dynamic_remove",
    "ceiling_remove",
    "manual_remove",
    "floor_auto",
    "wall_auto",
    "column_auto",
    "other_auto_keep",
]

DEFAULT_LABEL_IDS_NEW = {
    "unlabeled": 0,
    "protected_object": 1,
    "dynamic_remove": 2,
    "ceiling_remove": 3,
    "manual_remove": 4,
    "floor_auto": 10,
    "wall_auto": 11,
    "column_auto": 12,
    "other_auto_keep": 13,
}

DEFAULT_LABEL_IDS_OLD = {
    "unlabeled": 0,
    "protected_object": 1,
    "dynamic_remove": 2,
    "ceiling_remove": 3,
    "manual_remove": 4,
    "floor_auto": 5,
    "wall_auto": 6,
    "column_auto": 7,
    "other_auto_keep": 8,
}

DISPLAY_RGB_BY_NAME = {
    "unlabeled": (160, 160, 160),
    "protected_object": (255, 165, 0),
    "dynamic_remove": (255, 0, 0),
    "ceiling_remove": (180, 0, 255),
    "manual_remove": (80, 80, 80),
    "floor_auto": (80, 220, 80),
    "wall_auto": (40, 100, 255),
    "column_auto": (0, 200, 255),
    "other_auto_keep": (180, 180, 180),
}


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def npz_get(data, keys, default=None):
    for k in keys:
        if k in data:
            return data[k]
    return default


def decode_label_names(raw):
    if raw is None:
        return {}
    try:
        arr = np.asarray(raw, dtype=object).reshape(-1)
    except Exception:
        return {}
    out = {}
    for i, v in enumerate(arr):
        try:
            if isinstance(v, bytes):
                name = v.decode("utf-8", errors="ignore")
            else:
                name = str(v)
            name = name.strip()
        except Exception:
            continue
        if name in CANONICAL_NAMES:
            out[name] = i
    return out


def build_label_ids(data, labels):
    """Infer label ids from npz label_names and actual label distribution.

    New 06 uses floor/wall/column/other = 10/11/12/13, older 07 used 5/6/7/8.
    The previous error came from hard-coding old ids while 06 produced new ids.
    """
    label_names_raw = npz_get(data, ["label_names", "class_names", "label_name_array"])
    ids_from_names = decode_label_names(label_names_raw)
    ids = DEFAULT_LABEL_IDS_NEW.copy()
    ids.update(ids_from_names)

    present = set(np.unique(labels).astype(int).tolist())
    # If label_names is absent and old ids are present but new ids are not, use old mapping.
    if not ids_from_names:
        has_new_auto = any(v in present for v in [10, 11, 12, 13])
        has_old_auto = any(v in present for v in [5, 6, 7, 8])
        if has_old_auto and not has_new_auto:
            ids = DEFAULT_LABEL_IDS_OLD.copy()

    # Sanity fallback: user labels 1-4 are stable across all versions.
    for k in ["unlabeled", "protected_object", "dynamic_remove", "ceiling_remove", "manual_remove"]:
        ids.setdefault(k, DEFAULT_LABEL_IDS_NEW[k])
    return ids


def label_colors(labels, label_ids):
    labels = np.asarray(labels).astype(int)
    out = np.zeros((len(labels), 3), dtype=np.uint8)
    out[:] = np.array((30, 30, 30), dtype=np.uint8)
    for name, lab_id in label_ids.items():
        if name in DISPLAY_RGB_BY_NAME:
            out[labels == int(lab_id)] = np.array(DISPLAY_RGB_BY_NAME[name], dtype=np.uint8)
    return out


def load_npz(path):
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())
    xyz = npz_get(data, ["xyz", "points", "xyz_original", "points_xyz"])
    if xyz is None:
        raise KeyError(f"Cannot find xyz/points in {path}; keys={keys}")
    xyz = np.asarray(xyz, dtype=np.float64)

    colors = npz_get(data, ["colors", "rgb", "rgbs"])
    if colors is None:
        colors = np.full((len(xyz), 3), 180, dtype=np.uint8)
    colors = np.asarray(colors)
    if colors.dtype != np.uint8:
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    if colors.ndim == 1:
        colors = np.repeat(colors[:, None], 3, axis=1).astype(np.uint8)

    labels = npz_get(data, ["labels", "auto_labels", "semantic_labels", "label_ids", "user_labels"])
    if labels is None:
        raise KeyError(f"Cannot find labels/auto_labels/semantic_labels in {path}; keys={keys}")
    labels = np.asarray(labels).astype(np.int32).reshape(-1)
    if len(labels) != len(xyz):
        raise ValueError(f"labels length {len(labels)} != xyz length {len(xyz)}")

    label_ids = build_label_ids(data, labels)

    xy_local = npz_get(data, ["xy_local_corrected", "xy_field_corrected", "xy_corrected", "xy_after_field"])
    if xy_local is not None:
        xy_local = np.asarray(xy_local, dtype=np.float64)[:, :2]
    else:
        xy_field = npz_get(data, ["xy_field", "local_xy_field", "xy_offsets", "xy_delta"])
        if xy_field is not None:
            xy_field = np.asarray(xy_field, dtype=np.float64)
            xy_local = xyz[:, :2] + xy_field[:, :2]
        else:
            xy_local = xyz[:, :2].copy()

    target_xy = npz_get(data, [
        "structure_target_xy", "nearest_boundary_xy", "target_boundary_xy",
        "wall_target_xy", "boundary_target_xy"
    ])
    if target_xy is not None:
        target_xy = np.asarray(target_xy, dtype=np.float64)[:, :2]

    dist_boundary = npz_get(data, ["dist_boundary", "distance_to_boundary", "nearest_boundary_dist"])
    if dist_boundary is not None:
        dist_boundary = np.asarray(dist_boundary, dtype=np.float64).reshape(-1)
        if len(dist_boundary) != len(xyz):
            dist_boundary = None

    floor_bias = npz_get(data, ["floor_bias", "local_floor_bias", "floor_z_bias", "floor_bias_per_point"])
    if floor_bias is not None:
        floor_bias = np.asarray(floor_bias, dtype=np.float64).reshape(-1)
        if len(floor_bias) != len(xyz):
            floor_bias = None

    return {
        "data": data,
        "keys": keys,
        "xyz": xyz,
        "colors": colors,
        "labels": labels,
        "label_ids": label_ids,
        "xy_local": xy_local,
        "target_xy": target_xy,
        "dist_boundary": dist_boundary,
        "floor_bias": floor_bias,
    }


def mask_for(labels, label_ids, name):
    return labels == int(label_ids[name])


def robust_median(x, fallback=0.0):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float(fallback)
    return float(np.median(x))


def estimate_stable_floor_bias(xyz, labels, label_ids, floor_bias=None, trim=(5, 95)):
    floor_mask = mask_for(labels, label_ids, "floor_auto")
    if floor_bias is not None:
        fb = floor_bias[floor_mask] if np.any(floor_mask) else floor_bias
        fb = fb[np.isfinite(fb)]
        if len(fb) > 100:
            lo, hi = np.percentile(fb, trim)
            fb2 = fb[(fb >= lo) & (fb <= hi)]
            return robust_median(fb2 if len(fb2) else fb)
    if np.any(floor_mask):
        z = xyz[floor_mask, 2]
        lo, hi = np.percentile(z, trim)
        z2 = z[(z >= lo) & (z <= hi)]
        return robust_median(z2 if len(z2) else z)
    return float(np.percentile(xyz[:, 2], 8))


def smooth_floor_bias(floor_bias, global_bias, blend=0.12, max_dev=0.16):
    if floor_bias is None:
        return None
    fb = np.asarray(floor_bias, dtype=np.float64)
    dev = np.clip(fb - global_bias, -max_dev, max_dev)
    return global_bias + blend * dev


def write_ply_fast(path, xyz, colors):
    xyz = np.asarray(xyz, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(len(xyz)):
            f.write(f"{xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f} {int(colors[i,0])} {int(colors[i,1])} {int(colors[i,2])}\n")


def save_stats_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in rows.items():
            w.writerow([k, v])


def weighted_median(values, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.nan
    v = values[valid]
    w = weights[valid]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    c = np.cumsum(w)
    cutoff = 0.5 * c[-1]
    return float(v[np.searchsorted(c, cutoff)])


def compute_structure_base_adjustment(xy, z_shifted, structure_mask, floor_z=0.0,
                                      grid_size=0.45, smooth_radius=1.8, smooth_knn=10,
                                      min_points=18, base_percentile=4.0,
                                      max_correction=0.50):
    """Smoothly estimate a base-height correction for wall/column points.

    This is designed to handle raised wall outlier segments without using noisy per-point local
    floor bias. It works on local XY bins and then smooths the base offset over neighboring bins.
    """
    n = len(xy)
    corr = np.zeros(n, dtype=np.float64)
    if cKDTree is None or not np.any(structure_mask):
        return corr, {"structure_base_cells": 0, "structure_base_valid_cells": 0, "structure_base_mean_corr": 0.0}

    idx = np.flatnonzero(structure_mask)
    p = xy[idx]
    z = z_shifted[idx]
    valid = np.isfinite(p).all(axis=1) & np.isfinite(z)
    idx = idx[valid]
    p = p[valid]
    z = z[valid]
    if len(idx) < min_points:
        return corr, {"structure_base_cells": 0, "structure_base_valid_cells": 0, "structure_base_mean_corr": 0.0}

    origin = np.min(p, axis=0)
    cell = np.floor((p - origin) / grid_size).astype(np.int64)
    # group by 2D cell
    order = np.lexsort((cell[:, 1], cell[:, 0]))
    cell_sorted = cell[order]
    idx_sorted = idx[order]
    z_sorted = z[order]
    unique_cells, start = np.unique(cell_sorted, axis=0, return_index=True)
    start = list(start) + [len(cell_sorted)]

    centers = []
    base_vals = []
    counts = []
    for ci in range(len(unique_cells)):
        a, b = start[ci], start[ci + 1]
        if b - a < min_points:
            continue
        zz = z_sorted[a:b]
        base = float(np.percentile(zz, base_percentile))
        # Only positive base gaps need correction. Negative/tiny values are ignored.
        base_corr = np.clip(base - floor_z, 0.0, max_correction)
        centers.append(origin + (unique_cells[ci].astype(float) + 0.5) * grid_size)
        base_vals.append(base_corr)
        counts.append(b - a)

    if len(centers) == 0:
        return corr, {"structure_base_cells": int(len(unique_cells)), "structure_base_valid_cells": 0, "structure_base_mean_corr": 0.0}

    centers = np.asarray(centers, dtype=np.float64)
    base_vals = np.asarray(base_vals, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    tree = cKDTree(centers)
    k = min(smooth_knn, len(centers))
    d, nn = tree.query(p, k=k, workers=-1)
    if k == 1:
        d = d[:, None]
        nn = nn[:, None]
    w = 1.0 / (d + 0.08) ** 2
    w[d > smooth_radius] = 0.0
    w *= counts[nn]
    local_corr = np.zeros(len(p), dtype=np.float64)
    for i in range(len(p)):
        local_corr[i] = weighted_median(base_vals[nn[i]], w[i])
        if not np.isfinite(local_corr[i]):
            local_corr[i] = 0.0
    corr[idx] = np.clip(local_corr, 0.0, max_correction)
    meta = {
        "structure_base_cells": int(len(unique_cells)),
        "structure_base_valid_cells": int(len(centers)),
        "structure_base_mean_corr": float(np.mean(local_corr)) if len(local_corr) else 0.0,
        "structure_base_p90_corr": float(np.percentile(local_corr, 90)) if len(local_corr) else 0.0,
    }
    return corr, meta


def save_height_preview(path, before_xyz, after_xyz, keep_mask, max_points=100000):
    if plt is None:
        return

    idx = np.flatnonzero(keep_mask)
    if len(idx) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(idx, size=max_points, replace=False)

    b = before_xyz[idx]
    a = after_xyz[idx]

    z_all = np.r_[b[:, 2], a[:, 2]]
    zmin = min(float(np.nanpercentile(z_all, 1)), 0.0)
    zmax = max(float(np.nanpercentile(z_all, 99)), 1.5)

    # Use tight shared XY limits for both panels.
    all_xy = np.vstack([b[:, :2], a[:, :2]])
    x_min, y_min = np.nanmin(all_xy, axis=0)
    x_max, y_max = np.nanmax(all_xy, axis=0)

    x_range = max(float(x_max - x_min), 1e-6)
    y_range = max(float(y_max - y_min), 1e-6)

    pad_ratio = 0.015
    x_pad = x_range * pad_ratio
    y_pad = y_range * pad_ratio

    xlim = (x_min - x_pad, x_max + x_pad)
    ylim = (y_min - y_pad, y_max + y_pad)

    # The map is tall and narrow, so avoid a very wide figure.
    # Extra height prevents the colorbar / labels from looking cramped.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.2, 6.6),
        dpi=220,
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )

    titles = ["Before height correction", "After height correction"]
    point_sets = [b, a]

    scatters = []
    for ax, pts, title in zip(axes, point_sets, titles):
        sc = ax.scatter(
            pts[:, 0],
            pts[:, 1],
            c=pts[:, 2],
            s=0.75,
            cmap="viridis",
            vmin=zmin,
            vmax=zmax,
            linewidths=0,
            rasterized=True,
        )
        scatters.append(sc)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title, fontsize=12, pad=4)
        ax.set_xlabel("X (m)", fontsize=10)
        ax.grid(True, linewidth=0.25, alpha=0.25)
        ax.tick_params(axis="both", labelsize=8, pad=1)

    axes[0].set_ylabel("Y (m)", fontsize=10)
    axes[1].tick_params(labelleft=False)

    cbar = fig.colorbar(
        scatters[1],
        ax=axes,
        shrink=0.78,
        pad=0.1,
        fraction=0.032,
    )
    cbar.set_label("Z (m)", fontsize=10)
    cbar.ax.tick_params(labelsize=8, pad=1)

    fig.subplots_adjust(
        left=0.060,
        right=0.850,
        top=0.935,
        bottom=0.085,
        wspace=0.050,
    )

    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def save_label_preview(path, xyz, labels, label_ids, keep_mask, max_points=100000):
    if plt is None:
        return
    idx = np.flatnonzero(keep_mask)
    if len(idx) > max_points:
        rng = np.random.default_rng(43)
        idx = rng.choice(idx, size=max_points, replace=False)
    p = xyz[idx]
    c = label_colors(labels[idx], label_ids) / 255.0
    fig, ax = plt.subplots(figsize=(7, 8), constrained_layout=True)
    ax.scatter(p[:, 0], p[:, 1], c=c, s=1)
    ax.set_title("Corrected label preview")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autolabel_npz", default="output/06_reference_autolabel/reference_autolabel_points.npz")
    ap.add_argument("--geometry_npz", default="output/04_geometry_filter/static_geometry_prior.npz")
    ap.add_argument("--out_dir", default="output/07_reference_correction")
    ap.add_argument("--floor_z", type=float, default=0.0)

    ap.add_argument("--z_mode", choices=["global", "weak_local"], default="global")
    ap.add_argument("--local_z_blend", type=float, default=0.08)
    ap.add_argument("--local_z_max_dev", type=float, default=0.12)

    ap.add_argument("--promote_residual_floor", action="store_true", default=True)
    ap.add_argument("--no_promote_residual_floor", dest="promote_residual_floor", action="store_false")
    ap.add_argument("--residual_floor_min_z", type=float, default=-0.20)
    ap.add_argument("--residual_floor_max_z", type=float, default=0.45)
    ap.add_argument("--residual_floor_near_wall_max_z", type=float, default=0.26,
                    help="Near wall/column boundary use a stricter floor promotion threshold.")
    ap.add_argument("--residual_floor_boundary_near", type=float, default=0.16)

    ap.add_argument("--structure_snap_blend", type=float, default=0.82)
    ap.add_argument("--structure_max_snap_dist", type=float, default=0.70)
    ap.add_argument("--structure_base_snap_height", type=float, default=0.08)
    ap.add_argument("--structure_base_smooth", action="store_true", default=True)
    ap.add_argument("--no_structure_base_smooth", dest="structure_base_smooth", action="store_false")
    ap.add_argument("--structure_base_grid", type=float, default=0.45)
    ap.add_argument("--structure_base_radius", type=float, default=1.8)
    ap.add_argument("--structure_base_knn", type=int, default=10)
    ap.add_argument("--structure_base_max_corr", type=float, default=0.45)
    ap.add_argument("--structure_base_percentile", type=float, default=4.0)

    ap.add_argument("--no_correct_object_z", action="store_true")
    ap.add_argument("--clip_min_z", type=float, default=-0.05)
    args = ap.parse_args()
    ensure_dir(args.out_dir)

    item = load_npz(args.autolabel_npz)
    xyz = item["xyz"]
    colors = item["colors"]
    labels = item["labels"].copy()
    label_ids = item["label_ids"]
    xy_local = item["xy_local"]
    target_xy = item["target_xy"]
    dist_boundary = item["dist_boundary"]
    floor_bias = item["floor_bias"]

    n = len(xyz)
    remove_mask = mask_for(labels, label_ids, "dynamic_remove") | mask_for(labels, label_ids, "ceiling_remove") | mask_for(labels, label_ids, "manual_remove")
    protected_mask = mask_for(labels, label_ids, "protected_object")
    floor_mask = mask_for(labels, label_ids, "floor_auto")
    structure_mask = mask_for(labels, label_ids, "wall_auto") | mask_for(labels, label_ids, "column_auto")

    global_bias = estimate_stable_floor_bias(xyz, labels, label_ids, floor_bias=floor_bias)
    if args.z_mode == "weak_local":
        stable_bias_arr = smooth_floor_bias(floor_bias, global_bias, blend=args.local_z_blend, max_dev=args.local_z_max_dev)
        if stable_bias_arr is None:
            stable_bias_arr = np.full(n, global_bias, dtype=np.float64)
    else:
        stable_bias_arr = np.full(n, global_bias, dtype=np.float64)

    z_shifted = xyz[:, 2] - stable_bias_arr + args.floor_z

    # Complete floor promotion. This is intentionally not dependent on 06 floor_auto only.
    residual_floor_mask = np.zeros(n, dtype=bool)
    if args.promote_residual_floor:
        eligible = ~(remove_mask | protected_mask | structure_mask)
        zmax = np.full(n, args.residual_floor_max_z, dtype=np.float64)
        if dist_boundary is not None:
            near = dist_boundary <= args.residual_floor_boundary_near
            zmax[near] = np.minimum(zmax[near], args.residual_floor_near_wall_max_z)
        residual_floor_mask = eligible & (z_shifted >= args.residual_floor_min_z) & (z_shifted <= zmax)
        floor_mask = floor_mask | residual_floor_mask
        labels[residual_floor_mask] = int(label_ids["floor_auto"])

    corrected = xyz.copy()
    corrected[:, :2] = xy_local

    # Floor exactly on z=0.
    corrected[floor_mask, 2] = args.floor_z

    # Base Z for all non-floor kept things: stable global shift.
    corrected[~floor_mask, 2] = z_shifted[~floor_mask]

    # Smooth wall/column base correction to close small gaps and correct raised wall outlier segments.
    base_corr = np.zeros(n, dtype=np.float64)
    base_meta = {"structure_base_cells": 0, "structure_base_valid_cells": 0, "structure_base_mean_corr": 0.0}
    if args.structure_base_smooth and np.any(structure_mask):
        base_corr, base_meta = compute_structure_base_adjustment(
            xy_local,
            z_shifted,
            structure_mask,
            floor_z=args.floor_z,
            grid_size=args.structure_base_grid,
            smooth_radius=args.structure_base_radius,
            smooth_knn=args.structure_base_knn,
            base_percentile=args.structure_base_percentile,
            max_correction=args.structure_base_max_corr,
        )
        corrected[structure_mask, 2] = corrected[structure_mask, 2] - base_corr[structure_mask]

    # Structure XY snapping/blending. 06 already prepared a detail-preserving target where available.
    if np.any(structure_mask) and target_xy is not None:
        sidx = np.flatnonzero(structure_mask)
        target = target_xy[sidx]
        local = xy_local[sidx]
        valid_target = np.isfinite(target).all(axis=1)
        if dist_boundary is not None:
            valid_target &= dist_boundary[sidx] <= args.structure_max_snap_dist
        blend = float(np.clip(args.structure_snap_blend, 0.0, 1.0))
        new_xy = local.copy()
        new_xy[valid_target] = (1.0 - blend) * local[valid_target] + blend * target[valid_target]
        corrected[sidx, :2] = new_xy

    # Structure base cleanup: only very low base points snap to floor, not all wall points.
    if np.any(structure_mask):
        sidx = np.flatnonzero(structure_mask)
        low = corrected[sidx, 2] < (args.floor_z + args.structure_base_snap_height)
        corrected[sidx[low], 2] = args.floor_z

    # Protected objects: follow local XY and stable global Z bias; not wall/floor snapped.
    if args.no_correct_object_z:
        corrected[protected_mask, 2] = xyz[protected_mask, 2]

    # Remove labels.
    keep_mask = ~remove_mask
    corrected[:, 2] = np.maximum(corrected[:, 2], args.clip_min_z)
    corrected[floor_mask, 2] = args.floor_z

    kept_xyz = corrected[keep_mask]
    kept_colors = colors[keep_mask]
    kept_labels = labels[keep_mask]

    out_npz = os.path.join(args.out_dir, "vslam_reference_corrected_points.npz")
    np.savez_compressed(
        out_npz,
        xyz=kept_xyz,
        colors=kept_colors,
        labels=kept_labels,
        original_xyz=xyz,
        original_labels=item["labels"],
        corrected_full_xyz=corrected,
        keep_mask=keep_mask,
        stable_global_floor_bias=global_bias,
        stable_bias=stable_bias_arr,
        residual_floor_mask=residual_floor_mask,
        structure_base_correction=base_corr,
        label_ids=np.array(json.dumps(label_ids), dtype=object),
        label_names=np.array([name for name in CANONICAL_NAMES], dtype=object),
    )

    write_ply_fast(os.path.join(args.out_dir, "vslam_reference_corrected_rgb.ply"), kept_xyz, kept_colors)
    write_ply_fast(os.path.join(args.out_dir, "vslam_reference_corrected_labels.ply"), kept_xyz, label_colors(kept_labels, label_ids))
    save_height_preview(os.path.join(args.out_dir, "reference_correction_height_before_after.png"), xyz, corrected, keep_mask)
    save_label_preview(os.path.join(args.out_dir, "reference_correction_label_preview.png"), corrected, labels, label_ids, keep_mask)

    counts = {name: int(np.sum(labels == lab_id)) for name, lab_id in label_ids.items() if name in CANONICAL_NAMES}
    stats = {
        "input_points": int(n),
        "kept_points": int(np.sum(keep_mask)),
        "removed_points": int(np.sum(remove_mask)),
        "stable_global_floor_bias": float(global_bias),
        "z_mode": args.z_mode,
        "promote_residual_floor": bool(args.promote_residual_floor),
        "residual_floor_promoted_points": int(np.sum(residual_floor_mask)),
        "floor_auto_points_after_promotion": int(np.sum(floor_mask)),
        "structure_points": int(np.sum(structure_mask)),
        "protected_object_points": int(np.sum(protected_mask)),
        "mean_z_before_kept": float(np.mean(xyz[keep_mask, 2])) if np.any(keep_mask) else 0.0,
        "mean_z_after_kept": float(np.mean(kept_xyz[:, 2])) if len(kept_xyz) else 0.0,
        "median_z_after_floor": float(np.median(corrected[floor_mask, 2])) if np.any(floor_mask) else 0.0,
    }
    stats.update({f"label_count_{k}": v for k, v in counts.items()})
    stats.update(base_meta)
    stats["label_id_mapping"] = json.dumps(label_ids, ensure_ascii=False)

    save_stats_csv(os.path.join(args.out_dir, "reference_correction_stats.csv"), stats)
    with open(os.path.join(args.out_dir, "reference_correction_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "args": vars(args), "label_ids": label_ids}, f, indent=2, ensure_ascii=False)

    print(f"Saved: {out_npz}")
    print(f"Label mapping: {label_ids}")
    print(f"Stable global floor bias: {global_bias:.4f} m")
    print(f"Residual floor promoted: {int(np.sum(residual_floor_mask))} points")
    print(f"Structure points: {int(np.sum(structure_mask))}, base cells: {base_meta.get('structure_base_valid_cells', 0)}")
    print(f"Kept: {int(np.sum(keep_mask))} / {n}")


if __name__ == "__main__":
    main()
