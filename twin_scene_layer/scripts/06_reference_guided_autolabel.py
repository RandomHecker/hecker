#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_reference_guided_autolabel_COLUMN_COMPONENT_TARGET_v7.py

Local-field reference-guided autolabeling for VSLAM RGB point clouds.

Version v7: detail-preserving local XY field + vertical-plane cue + compact reference-component correction for columns/small obstacles.

Design intent:
- Do NOT globally warp the whole VSLAM point cloud by default.
- Use the calibrated twin/reference map as a structural prior.
- Estimate a smooth local XY correction field from reliable structure points.
- Estimate a local floor-height bias field from floor-like low-envelope points.
- Output labels, local correction fields, and detail-preserving structure targets for 07 to apply consistently.

This stage performs diagnosis and labeling, not final destructive correction.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception as exc:
    raise RuntimeError("scipy is required: pip install scipy") from exc

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


LABELS = {
    0: "unlabeled",
    1: "protected_object",
    2: "dynamic_remove",
    3: "ceiling_remove",
    4: "manual_remove",
    10: "floor_auto",
    11: "wall_auto",
    12: "column_auto",
    13: "other_auto_keep",
}

NAME_TO_ID = {v: k for k, v in LABELS.items()}
REMOVE_IDS = {NAME_TO_ID["dynamic_remove"], NAME_TO_ID["ceiling_remove"], NAME_TO_ID["manual_remove"]}
PROTECTED_ID = NAME_TO_ID["protected_object"]
FLOOR_ID = NAME_TO_ID["floor_auto"]
WALL_ID = NAME_TO_ID["wall_auto"]
COLUMN_ID = NAME_TO_ID["column_auto"]
KEEP_ID = NAME_TO_ID["other_auto_keep"]


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def npz_get(data, names, default=None):
    for n in names:
        if n in data:
            return data[n]
    return default


def load_scene_npz(path):
    data = np.load(path, allow_pickle=True)
    xyz = npz_get(data, ["xyz", "points", "points_xyz"])
    colors = npz_get(data, ["colors", "rgb", "colors_rgb"], None)
    if xyz is None:
        raise KeyError(f"Cannot find xyz/points in {path}; keys={list(data.keys())}")
    xyz = np.asarray(xyz, dtype=np.float64)
    if colors is None:
        colors = np.full((len(xyz), 3), 180, dtype=np.uint8)
    else:
        colors = np.asarray(colors)
        if colors.dtype != np.uint8:
            colors = np.clip(colors, 0, 255).astype(np.uint8)
    return xyz, colors


def load_annotation_npz(path, n_points):
    if path is None or not os.path.exists(path):
        return np.zeros(n_points, dtype=np.int32), {}
    data = np.load(path, allow_pickle=True)

    # Compatible with multiple outputs from 05a/05c:
    # - 05a GUI may save labels / semantic_labels / label_ids
    # - 05c ceiling cleanup saves user_labels and original_user_labels
    labels = npz_get(
        data,
        ["labels", "semantic_labels", "label_ids", "user_labels", "original_user_labels"],
        None,
    )
    if labels is None:
        raise KeyError(
            f"Cannot find labels/semantic_labels/user_labels in {path}; "
            f"keys={list(data.keys())}"
        )

    labels = np.asarray(labels, dtype=np.int32).reshape(-1)
    if len(labels) != n_points:
        raise ValueError(f"annotation labels length {len(labels)} != scene points {n_points}")

    meta = {}
    label_keys = {"labels", "semantic_labels", "label_ids", "user_labels", "original_user_labels"}
    for k in data.keys():
        if k not in label_keys:
            try:
                meta[k] = data[k]
            except Exception:
                pass
    return labels, meta


def load_geometry_npz(path):
    data = np.load(path, allow_pickle=True)
    boundary = npz_get(data, ["twin_boundary_points", "sample_points", "boundary_points", "points"])
    occ = npz_get(data, ["twin_occ_points", "occupied_points", "occ_points"], None)
    if boundary is None:
        raise KeyError(f"Cannot find twin_boundary_points/sample_points in {path}; keys={list(data.keys())}")
    boundary = np.asarray(boundary, dtype=np.float64)
    if boundary.shape[1] >= 2:
        boundary_xy = boundary[:, :2]
    else:
        raise ValueError("boundary points must have at least x,y columns")
    if occ is not None:
        occ = np.asarray(occ, dtype=np.float64)
        occ_xy = occ[:, :2]
    else:
        occ_xy = boundary_xy
    return boundary_xy, occ_xy


def save_ply_xyzrgb(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.uint8)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def label_colors(labels):
    table = {
        0: (160, 160, 160),
        1: (255, 170, 0),
        2: (220, 40, 40),
        3: (160, 50, 255),
        4: (255, 0, 255),
        10: (70, 220, 70),
        11: (30, 90, 255),
        12: (0, 190, 255),
        13: (210, 210, 210),
    }
    out = np.zeros((len(labels), 3), dtype=np.uint8)
    for k, c in table.items():
        out[labels == k] = c
    unknown = ~np.isin(labels, list(table.keys()))
    out[unknown] = (255, 255, 255)
    return out


def downsample_indices(n, max_points, seed=0):
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, max_points, replace=False))


def robust_low_envelope_floor_bias(xyz, user_labels, grid_size=0.40, low_percentile=8.0, smooth_radius_cells=2):
    """Estimate a smooth local floor height field z_floor(x,y).

    This does not assume floor is already z=0. It estimates the local lower envelope
    while excluding protected/remove labels. Output is per-point local bias.
    """
    xy = xyz[:, :2]
    z = xyz[:, 2]
    valid = ~np.isin(user_labels, [PROTECTED_ID, *REMOVE_IDS])
    if valid.sum() < 100:
        base = np.percentile(z, low_percentile)
        return np.full(len(xyz), base), {"floor_source": "global_percentile_fallback", "floor_global": float(base)}

    min_xy = xy.min(axis=0)
    ij = np.floor((xy - min_xy) / grid_size).astype(np.int32)
    key = ij[:, 0].astype(np.int64) * 1000000 + ij[:, 1].astype(np.int64)
    unique_keys, inv = np.unique(key[valid], return_inverse=True)
    valid_idx = np.where(valid)[0]
    cell_z = {}
    for ci, uk in enumerate(unique_keys):
        vals = z[valid_idx[inv == ci]]
        if len(vals) >= 8:
            cell_z[int(uk)] = float(np.percentile(vals, low_percentile))
    if len(cell_z) < 10:
        base = np.percentile(z[valid], low_percentile)
        return np.full(len(xyz), base), {"floor_source": "global_percentile_fallback", "floor_global": float(base)}

    # Fill per point from own cell or nearest populated cell in grid coordinate space.
    keys_arr = np.array(list(cell_z.keys()), dtype=np.int64)
    vals_arr = np.array([cell_z[int(k)] for k in keys_arr], dtype=np.float64)
    ci_arr = np.column_stack((keys_arr // 1000000, keys_arr % 1000000)).astype(np.float64)
    tree = cKDTree(ci_arr)
    point_ci = np.column_stack((key // 1000000, key % 1000000)).astype(np.float64)
    # k neighbor smooth in grid domain
    k = min(9, len(ci_arr))
    d, nn = tree.query(point_ci, k=k)
    if k == 1:
        local = vals_arr[nn]
    else:
        w = 1.0 / (np.asarray(d) + 1e-3)
        local = (vals_arr[nn] * w).sum(axis=1) / w.sum(axis=1)
    meta = {
        "floor_source": "auto_lower_envelope_grid",
        "floor_grid_size": float(grid_size),
        "floor_cells": int(len(cell_z)),
        "floor_bias_median": float(np.median(local)),
        "floor_bias_mean": float(np.mean(local)),
    }
    return local.astype(np.float64), meta


def estimate_global_similarity_diagnostic(xyz, user_labels, boundary_xy, args):
    """Diagnostic only: estimate a conservative global similarity from structure candidates."""
    xy = xyz[:, :2]
    tree = cKDTree(boundary_xy)
    max_sample = min(args.global_fit_sample, len(xy))
    idx = downsample_indices(len(xy), max_sample, seed=77)
    xy_s = xy[idx]
    labels_s = user_labels[idx]
    # exclude human/object/noise labels from global diagnostic
    keep = ~np.isin(labels_s, [PROTECTED_ID, *REMOVE_IDS])
    xy_s = xy_s[keep]
    if len(xy_s) < 1000:
        return {"accepted": False, "reason": "too_few_candidate_points"}
    d, nn = tree.query(xy_s, k=1)
    structure = d < args.structure_candidate_dist
    src = xy_s[structure]
    dst = boundary_xy[nn[structure]]
    if len(src) < 1000:
        return {"accepted": False, "reason": "too_few_structure_matches", "used": int(len(src))}
    # trim pairs
    dd = np.linalg.norm(src - dst, axis=1)
    cutoff = np.percentile(dd, args.global_fit_trim_percentile)
    good = dd <= cutoff
    src_g = src[good]
    dst_g = dst[good]
    if len(src_g) < 500:
        return {"accepted": False, "reason": "too_few_after_trim", "used": int(len(src_g))}
    s, R, t = fit_similarity_2d(src_g, dst_g, allow_scale=(not args.no_scale))
    # Clamp; if too large, diagnostic rejects.
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    before = dd[good]
    after_pts = (s * (R @ src_g.T)).T + t
    after = np.linalg.norm(after_pts - dst_g, axis=1)
    stats = {
        "used": int(len(src_g)),
        "before_mean": float(np.mean(before)),
        "before_median": float(np.median(before)),
        "after_mean": float(np.mean(after)),
        "after_median": float(np.median(after)),
        "scale": float(s),
        "yaw_deg": float(yaw),
        "tx": float(t[0]),
        "ty": float(t[1]),
    }
    accepted = (
        (stats["after_mean"] < stats["before_mean"] * args.global_accept_mean_ratio)
        and (stats["after_median"] < stats["before_median"] * args.global_accept_median_ratio)
        and (args.min_scale <= s <= args.max_scale)
        and (abs(yaw) <= args.max_yaw_deg)
        and (np.linalg.norm(t) <= args.max_translation)
    )
    stats["accepted"] = bool(accepted and args.apply_global_if_accepted)
    stats["diagnostic_only"] = bool(not args.apply_global_if_accepted)
    if not accepted:
        stats["reject_reason"] = "global_similarity_not_reliably_improving_or_too_large"
    return stats


def fit_similarity_2d(src, dst, allow_scale=True):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) != len(dst):
        raise ValueError(f"src/dst length mismatch: {len(src)} vs {len(dst)}")
    if len(src) == 0:
        return 1.0, np.eye(2), np.zeros(2)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    H = X.T @ Y / max(len(src), 1)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    if allow_scale:
        var = np.sum(X * X) / max(len(src), 1)
        s = float(np.sum(S) / max(var, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t



def estimate_vertical_plane_cue(xyz, floor_bias, args):
    """Return a boolean mask for points that live in locally vertical XY cells.

    This is a lightweight structural cue for wall/column faces that are not close
    enough to the nearest reference boundary in pure distance terms.  It does not
    try to semantically distinguish wall vs column; it only says "this local XY
    footprint has a tall vertical stack of points", which is useful for missing
    column/wall sides.
    """
    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=bool), {"vertical_cells": 0, "vertical_points": 0}

    xy = xyz[:, :2]
    z_rel = xyz[:, 2] - floor_bias
    g = float(args.vertical_grid_size)
    if g <= 0:
        return np.zeros(n, dtype=bool), {"vertical_cells": 0, "vertical_points": 0, "reason": "disabled"}

    ix = np.floor(xy[:, 0] / g).astype(np.int64)
    iy = np.floor(xy[:, 1] / g).astype(np.int64)
    key = ix * 1000003 + iy
    order = np.argsort(key)
    key_s = key[order]
    z_s = z_rel[order]

    vertical_key = set()
    start = 0
    while start < n:
        end = start + 1
        while end < n and key_s[end] == key_s[start]:
            end += 1
        count = end - start
        if count >= args.vertical_min_points_per_cell:
            vals = z_s[start:end]
            # Ignore extreme sparse outliers.  Use robust low/high quantiles.
            z_lo = float(np.percentile(vals, 10))
            z_hi = float(np.percentile(vals, 90))
            z_span = z_hi - z_lo
            high_count = int(np.sum(vals >= args.vertical_min_height))
            # A vertical wall/column cell should contain a reasonably tall stack.
            if z_span >= args.vertical_min_z_span and high_count >= args.vertical_min_high_points:
                vertical_key.add(int(key_s[start]))
        start = end

    mask = np.array([int(k) in vertical_key for k in key], dtype=bool)
    # Point-level height gate; this avoids labeling the floor samples in the same XY cell.
    mask &= z_rel >= args.structure_min_height
    meta = {
        "vertical_cells": int(len(vertical_key)),
        "vertical_points": int(np.sum(mask)),
        "vertical_grid_size": float(args.vertical_grid_size),
        "vertical_min_z_span": float(args.vertical_min_z_span),
    }
    return mask, meta



def estimate_compact_reference_components(boundary_xy, args):
    """Find compact, mostly closed reference-boundary components such as columns.

    The final twin boundary often contains both long wall chains and small compact
    components.  For small components, point-to-nearest-boundary can choose the
    wrong face when VSLAM captures only part of the object.  We therefore estimate
    a component-level centroid correction and let the whole observed component move
    together.
    """
    xy = np.asarray(boundary_xy, dtype=np.float64)
    if len(xy) == 0:
        return []
    grid = float(args.compact_component_grid)
    mn = xy.min(axis=0)
    cell = np.floor((xy - mn) / grid).astype(np.int64)
    cell_to_indices = {}
    for i, c in enumerate(cell):
        key = (int(c[0]), int(c[1]))
        cell_to_indices.setdefault(key, []).append(i)
    visited = set()
    comps = []
    neigh = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    for key in list(cell_to_indices.keys()):
        if key in visited:
            continue
        stack = [key]
        visited.add(key)
        comp_cells = []
        while stack:
            k = stack.pop()
            comp_cells.append(k)
            for dx, dy in neigh:
                nk = (k[0]+dx, k[1]+dy)
                if nk in cell_to_indices and nk not in visited:
                    visited.add(nk)
                    stack.append(nk)
        idx = np.concatenate([np.asarray(cell_to_indices[k], dtype=np.int64) for k in comp_cells])
        pts = xy[idx]
        if len(pts) < args.compact_component_min_boundary_points:
            continue
        bmin = pts.min(axis=0); bmax = pts.max(axis=0)
        size = bmax - bmin
        w, h = float(size[0]), float(size[1])
        area = max(w*h, 1e-9)
        aspect = max(w, h) / max(min(w, h), 1e-6)
        if (
            args.compact_component_min_size <= w <= args.compact_component_max_size
            and args.compact_component_min_size <= h <= args.compact_component_max_size
            and area <= args.compact_component_max_area
            and aspect <= args.compact_component_max_aspect
        ):
            comps.append({
                "indices": idx,
                "points": pts,
                "center": 0.5*(bmin+bmax),
                "bbox_min": bmin,
                "bbox_max": bmax,
                "width": w,
                "height": h,
                "area": area,
                "aspect": aspect,
            })
    return comps


def estimate_compact_component_cue(xyz, user_labels, boundary_xy, floor_bias, vertical_cue, args):
    """Estimate column/small-reference-component masks and component-level displacement.

    A compact reference component (e.g. a column) should not be corrected by each
    point snapping to its nearest boundary face.  If the observed VSLAM points are
    shifted relative to the reference component, nearest-boundary snapping may align
    the wrong face.  This function associates local vertical/structure points with
    compact reference components and assigns one coherent translation to that local
    component.
    """
    xy = xyz[:, :2]
    z_rel = xyz[:, 2] - floor_bias
    comps = estimate_compact_reference_components(boundary_xy, args)
    comp_mask = np.zeros(len(xyz), dtype=bool)
    comp_disp = np.zeros((len(xyz), 2), dtype=np.float64)
    comp_target = xy.copy()
    excluded = np.isin(user_labels, [PROTECTED_ID, *REMOVE_IDS])
    n_used = 0
    n_candidate = 0
    comp_debug = []
    for ci, comp in enumerate(comps):
        bmin = comp["bbox_min"] - args.compact_component_assoc_margin
        bmax = comp["bbox_max"] + args.compact_component_assoc_margin
        in_box = (
            (xy[:,0] >= bmin[0]) & (xy[:,0] <= bmax[0]) &
            (xy[:,1] >= bmin[1]) & (xy[:,1] <= bmax[1])
        )
        # Candidate points near this compact reference component.
        cand = (
            (~excluded) & in_box &
            (z_rel >= args.structure_min_height) &
            (z_rel <= args.structure_max_height)
        )
        # Prefer points that are locally vertical; if too few are detected, allow all structural-height points.
        vcand = cand & vertical_cue
        if np.sum(vcand) >= args.compact_component_min_observed_points:
            cand = vcand
        if np.sum(cand) < args.compact_component_min_observed_points:
            continue
        n_candidate += int(np.sum(cand))
        pts = xy[cand]
        # Robust observed center.  Median is less sensitive to one visible face being denser.
        obs_center = np.median(pts, axis=0)
        disp = comp["center"] - obs_center
        mag = float(np.linalg.norm(disp))
        if mag > args.compact_component_max_shift:
            disp = disp * (args.compact_component_max_shift / (mag + 1e-9))
            mag = args.compact_component_max_shift
        comp_mask[cand] = True
        comp_disp[cand] = disp
        comp_target[cand] = xy[cand] + disp
        n_used += 1
        comp_debug.append({
            "component": ci,
            "n_points": int(np.sum(cand)),
            "center_x": float(comp["center"][0]),
            "center_y": float(comp["center"][1]),
            "obs_x": float(obs_center[0]),
            "obs_y": float(obs_center[1]),
            "shift": mag,
            "bbox_w": float(comp["width"]),
            "bbox_h": float(comp["height"]),
        })
    meta = {
        "compact_components": int(len(comps)),
        "compact_components_used": int(n_used),
        "compact_candidate_points": int(n_candidate),
        "compact_selected_points": int(np.sum(comp_mask)),
        "compact_debug": comp_debug[:20],
    }
    return comp_mask, comp_disp, comp_target, meta

def build_local_xy_correction_field(xyz, user_labels, boundary_xy, floor_bias, args):
    """Estimate per-point XY displacement from structure candidates.

    For points likely on structure, displacement = nearest boundary - point.
    For floor/protected/other points, displacement is smoothly interpolated from nearby
    reliable structure displacement anchors, preserving scene consistency.
    """
    xy = xyz[:, :2]
    z_rel = xyz[:, 2] - floor_bias
    boundary_tree = cKDTree(boundary_xy)
    d_b, nn_b = boundary_tree.query(xy, k=1)
    nearest = boundary_xy[nn_b]
    disp_raw = nearest - xy

    excluded = np.isin(user_labels, [PROTECTED_ID, *REMOVE_IDS])
    vertical_cue, vertical_meta = estimate_vertical_plane_cue(xyz, floor_bias, args)
    comp_mask, comp_disp, comp_target, comp_meta = estimate_compact_component_cue(
        xyz, user_labels, boundary_xy, floor_bias, vertical_cue, args
    )
    # Structure anchors: either close to reference boundary, locally vertical and reasonably near it,
    # or associated with a compact reference component such as a column.
    # The vertical cue helps recover missing sides of columns/walls that are slightly outside the
    # strict distance threshold.
    close_anchor = (
        (~excluded)
        & (d_b <= args.structure_anchor_dist)
        & (z_rel >= args.structure_min_height)
        & (z_rel <= args.structure_max_height)
    )
    vertical_anchor = (
        (~excluded)
        & vertical_cue
        & (d_b <= args.vertical_structure_dist)
        & (z_rel >= args.structure_min_height)
        & (z_rel <= args.structure_max_height)
    )
    compact_anchor = comp_mask
    structure_anchor = close_anchor | vertical_anchor | compact_anchor
    anchor_idx = np.where(structure_anchor)[0]
    if len(anchor_idx) > args.max_anchor_points:
        anchor_idx = anchor_idx[downsample_indices(len(anchor_idx), args.max_anchor_points, seed=99)]

    disp_field = np.zeros_like(xy)
    conf = np.zeros(len(xy), dtype=np.float64)
    target_xy = nearest.copy()
    if np.any(comp_mask):
        target_xy[comp_mask] = comp_target[comp_mask]
    if len(anchor_idx) < 50:
        return disp_field, conf, d_b, nn_b, target_xy, comp_mask, {
            "n_anchors": int(len(anchor_idx)),
            "field_source": "none_too_few_anchors",
        }

    anchor_xy = xy[anchor_idx]
    # Detail-preserving displacement: far structure points receive stronger correction,
    # already-close structure points receive a smaller correction so VSLAM wall texture/detail is preserved.
    dist_norm = np.clip(d_b[anchor_idx] / max(args.structure_anchor_dist, 1e-6), 0.0, 1.5)
    adaptive_blend = args.anchor_blend_min + (args.anchor_blend_max - args.anchor_blend_min) * np.clip(dist_norm, 0.0, 1.0) ** args.anchor_blend_gamma
    vertical_boost = np.where(vertical_cue[anchor_idx], args.vertical_anchor_boost, 1.0)
    adaptive_blend = np.clip(adaptive_blend * vertical_boost, 0.0, 1.0)
    anchor_disp = disp_raw[anchor_idx] * adaptive_blend[:, None]
    # For compact components, use one coherent component-level displacement instead of nearest-face snapping.
    anchor_disp = np.where(comp_mask[anchor_idx, None], comp_disp[anchor_idx], anchor_disp)
    # Structure target for 07.  For ordinary walls, this is a detail-preserving partial target;
    # for compact components, this is the component-coherent target.  07 may still blend further.
    target_xy = xy + disp_raw * (args.anchor_blend_min + (args.anchor_blend_max - args.anchor_blend_min) * np.clip(d_b / max(args.structure_anchor_dist, 1e-6), 0.0, 1.0) ** args.anchor_blend_gamma)[:, None]
    target_xy[comp_mask] = comp_target[comp_mask]
    # IDW strength still prioritizes closer and more reliable anchors, but does not force complete snapping.
    anchor_strength = np.clip(1.0 - d_b[anchor_idx] / max(args.vertical_structure_dist, 1e-6), 0.05, 1.0)
    ktree = cKDTree(anchor_xy)
    k = min(args.field_knn, len(anchor_idx))
    dist, ind = ktree.query(xy, k=k, distance_upper_bound=args.field_radius)
    if k == 1:
        valid = np.isfinite(dist) & (ind < len(anchor_idx))
        w = np.zeros(len(xy), dtype=np.float64)
        w[valid] = anchor_strength[ind[valid]] / (dist[valid] + args.field_eps)
        disp_field[valid] = anchor_disp[ind[valid]]
        conf[valid] = np.clip(w[valid] / (w[valid] + 1.0), 0, 1)
    else:
        dist = np.asarray(dist)
        ind = np.asarray(ind)
        valid = np.isfinite(dist) & (ind < len(anchor_idx))
        w = np.zeros_like(dist, dtype=np.float64)
        w[valid] = anchor_strength[ind[valid]] / (dist[valid] + args.field_eps)
        sw = w.sum(axis=1)
        good = sw > 0
        disp_vals = anchor_disp[ind.clip(0, len(anchor_idx)-1)]
        disp_field[good] = (disp_vals[good] * w[good, :, None]).sum(axis=1) / sw[good, None]
        conf[good] = np.clip(sw[good] / (sw[good] + args.field_conf_scale), 0, 1)

    # Do not apply huge XY field. Keep local consistency but avoid tearing.
    mag = np.linalg.norm(disp_field, axis=1)
    too_big = mag > args.max_xy_field
    disp_field[too_big] *= (args.max_xy_field / (mag[too_big] + 1e-9))[:, None]
    meta = {
        "n_anchors": int(len(anchor_idx)),
        "field_source": "structure_anchor_idw",
        "field_radius": float(args.field_radius),
        "field_knn": int(args.field_knn),
        "mean_anchor_dist_to_boundary": float(np.mean(d_b[anchor_idx])) if len(anchor_idx) else None,
        "median_anchor_dist_to_boundary": float(np.median(d_b[anchor_idx])) if len(anchor_idx) else None,
        "n_vertical_anchor": int(np.sum(vertical_anchor)),
        "n_close_anchor": int(np.sum(close_anchor)),
        "n_compact_anchor": int(np.sum(compact_anchor)),
        "anchor_blend_min": float(args.anchor_blend_min),
        "anchor_blend_max": float(args.anchor_blend_max),
        "mean_field_conf": float(np.mean(conf)),
        "median_field_conf": float(np.median(conf)),
        "mean_field_magnitude": float(np.mean(np.linalg.norm(disp_field, axis=1))),
        "p90_field_magnitude": float(np.percentile(np.linalg.norm(disp_field, axis=1), 90)),
    }
    meta.update({f"vertical_{k}": v for k, v in vertical_meta.items()})
    meta.update({f"compact_{k}": v for k, v in comp_meta.items() if k != "compact_debug"})
    meta["compact_debug"] = comp_meta.get("compact_debug", [])
    return disp_field, conf, d_b, nn_b, target_xy, comp_mask, meta


def classify_points(xyz, user_labels, dist_boundary, floor_bias, field_conf, compact_mask, args):
    labels = np.full(len(xyz), KEEP_ID, dtype=np.int32)
    # Preserve user labels first
    labels[user_labels == PROTECTED_ID] = PROTECTED_ID
    for rid in REMOVE_IDS:
        labels[user_labels == rid] = rid

    locked = labels != KEEP_ID
    z_rel = xyz[:, 2] - floor_bias

    # wall/column/structure before floor, because wall bases can be close to floor.
    vertical_cue, vertical_meta = estimate_vertical_plane_cue(xyz, floor_bias, args)
    close_structure = (
        (~locked)
        & (dist_boundary <= args.structure_snap_dist)
        & (z_rel >= args.structure_min_height)
        & (z_rel <= args.structure_max_height)
    )
    vertical_structure = (
        (~locked)
        & vertical_cue
        & (dist_boundary <= args.vertical_structure_dist)
        & (z_rel >= args.structure_min_height)
        & (z_rel <= args.structure_max_height)
    )
    structure = close_structure | vertical_structure
    labels[structure] = WALL_ID
    # Compact reference components are labeled separately as column_auto so 07 can report them.
    column = (~locked) & compact_mask
    labels[column] = COLUMN_ID

    locked = labels != KEEP_ID
    # floor based on local floor field, not absolute z.
    floor = (
        (~locked)
        & (z_rel >= args.floor_min_rel_height)
        & (z_rel <= args.floor_max_height_above_bias)
        & (dist_boundary >= args.floor_min_boundary_dist)
    )
    labels[floor] = FLOOR_ID

    return labels


def plot_xy_refinement(out_path, xyz, colors, labels, boundary_xy, disp_field, conf, max_points=120000):
    if plt is None:
        return

    from matplotlib.lines import Line2D

    idx = downsample_indices(len(xyz), max_points, seed=101)
    xy = xyz[idx, :2]
    xy_after = xy + disp_field[idx] * conf[idx, None]
    labels_s = labels[idx]

    # Label colors used for the plotted points.
    c = label_colors(labels_s) / 255.0

    bidx = downsample_indices(len(boundary_xy), min(len(boundary_xy), 100000), seed=102)
    boundary_s = boundary_xy[bidx]

    # Use the same tight XY limits for both panels.
    # Include both before/after point clouds and reference boundary.
    all_xy = np.vstack([xy, xy_after, boundary_s])
    x_min, y_min = np.min(all_xy, axis=0)
    x_max, y_max = np.max(all_xy, axis=0)

    x_range = max(float(x_max - x_min), 1e-6)
    y_range = max(float(y_max - y_min), 1e-6)

    # Small padding only, to maximize figure space.
    pad_ratio = 0.015
    x_pad = x_range * pad_ratio
    y_pad = y_range * pad_ratio

    xlim = (x_min - x_pad, x_max + x_pad)
    ylim = (y_min - y_pad, y_max + y_pad)

    # Important:
    # The scene is tall and narrow. If figsize is too wide, equal aspect creates
    # huge blank space between the two subplots. Use a compact width instead.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 6.6),
        dpi=220,
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )

    titles = ["Before XY correction", "After XY correction"]
    point_sets = [xy, xy_after]

    for ax, pts, title in zip(axes, point_sets, titles):
        ax.scatter(
            boundary_s[:, 0],
            boundary_s[:, 1],
            s=0.18,
            c="black",
            alpha=0.35,
            linewidths=0,
            rasterized=True,
        )
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=0.28,
            c=c,
            alpha=0.88,
            linewidths=0,
            rasterized=True,
        )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title, fontsize=12, pad=4)
        ax.set_xlabel("X (m)", fontsize=10)
        ax.grid(True, linewidth=0.25, alpha=0.25)
        ax.tick_params(axis="both", labelsize=8, pad=1)

    axes[0].set_ylabel("Y (m)", fontsize=10)
    axes[1].tick_params(labelleft=False)

    # Legend labels without the word "auto".
    legend_name_map = {
        0: "Unlabeled",
        1: "Protected object",
        2: "Dynamic remove",
        3: "Ceiling remove",
        4: "Manual remove",
        10: "Floor",
        11: "Wall",
        12: "Column",
        13: "Other keep",
    }

    color_table = {
        0: (160, 160, 160),
        1: (255, 170, 0),
        2: (220, 40, 40),
        3: (160, 50, 255),
        4: (255, 0, 255),
        10: (70, 220, 70),
        11: (30, 90, 255),
        12: (0, 190, 255),
        13: (210, 210, 210),
    }

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="black",
            markeredgecolor="black",
            alpha=0.45,
            markersize=4,
            label="Reference boundary",
        )
    ]

    present_labels = sorted(int(v) for v in np.unique(labels_s))
    for lab in present_labels:
        if lab not in legend_name_map or lab not in color_table:
            continue
        rgb = np.array(color_table[lab], dtype=np.float64) / 255.0
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=rgb,
                markeredgecolor="none",
                markersize=4,
                label=legend_name_map[lab],
            )
        )

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=min(5, len(handles)),
        frameon=True,
        fontsize=8,
        handletextpad=0.5,
        columnspacing=1.0,
        borderpad=0.35,
    )

    # Compact layout:
    # - left/right make the panels closer to the figure boundary
    # - wspace controls the middle gap
    # - bottom reserves only a small band for the legend
    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        top=0.94,
        bottom=0.15,
        wspace=0.045,
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def plot_label_preview(out_path, xyz, labels, max_points=150000):
    if plt is None:
        return
    idx = downsample_indices(len(xyz), max_points, seed=103)
    xy = xyz[idx, :2]
    c = label_colors(labels[idx]) / 255.0
    fig, ax = plt.subplots(figsize=(8, 8), dpi=160)
    ax.scatter(xy[:, 0], xy[:, 1], s=0.35, c=c, alpha=0.9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Reference-guided auto labels")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)




def show_3d_preview(xyz, labels, boundary_xy, disp_field, conf, args):
    """Optional interactive 3D preview using PyVista, similar to the 05 GUI viewer.

    This is for human inspection only; it does not affect saved outputs.
    """
    try:
        import pyvista as pv
    except Exception as exc:
        print(f"[show_3d] PyVista not available: {exc}")
        return
    idx = downsample_indices(len(xyz), args.show_3d_max_points, seed=171)
    pts_before = xyz[idx].copy()
    pts_after = xyz[idx].copy()
    pts_after[:, :2] += disp_field[idx] * conf[idx, None]
    rgb = label_colors(labels[idx])
    bidx = downsample_indices(len(boundary_xy), min(len(boundary_xy), 120000), seed=172)
    boundary_pts = np.column_stack([boundary_xy[bidx, 0], boundary_xy[bidx, 1], np.zeros(len(bidx))])

    pl = pv.Plotter(window_size=(1400, 900))
    cloud_after = pv.PolyData(pts_after)
    cloud_after["colors"] = rgb
    pl.add_points(cloud_after, scalars="colors", rgb=True, point_size=3, render_points_as_spheres=False, label="after local field")
    cloud_before = pv.PolyData(pts_before)
    before_rgb = np.full((len(pts_before), 3), 180, dtype=np.uint8)
    cloud_before["colors"] = before_rgb
    pl.add_points(cloud_before, scalars="colors", rgb=True, point_size=1, opacity=0.18, render_points_as_spheres=False, label="before")
    bcloud = pv.PolyData(boundary_pts)
    pl.add_points(bcloud, color="black", point_size=2, opacity=0.65, render_points_as_spheres=False, label="twin boundary")
    pl.add_axes()
    pl.add_legend()
    pl.show_grid()
    pl.show(title="06 local field preview: label colors + twin boundary")

def write_stats_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        for k, v in rows.items():
            w.writerow([k, v])


def parse_args():
    p = argparse.ArgumentParser(description="Local-field reference-guided autolabeling for VSLAM scene layer")
    p.add_argument("--scene_npz", required=True)
    p.add_argument("--annotation_npz", required=True)
    p.add_argument("--geometry_npz", required=True)
    p.add_argument("--out_dir", default="output/06_reference_autolabel")

    # global diagnostic only
    p.add_argument("--apply_global_if_accepted", action="store_true", help="Not recommended; only applies if diagnostic improves both mean and median.")
    p.add_argument("--no_scale", action="store_true")
    p.add_argument("--min_scale", type=float, default=0.995)
    p.add_argument("--max_scale", type=float, default=1.005)
    p.add_argument("--max_yaw_deg", type=float, default=0.30)
    p.add_argument("--max_translation", type=float, default=0.05)
    p.add_argument("--global_fit_sample", type=int, default=120000)
    p.add_argument("--global_fit_trim_percentile", type=float, default=70.0)
    p.add_argument("--global_accept_mean_ratio", type=float, default=0.98)
    p.add_argument("--global_accept_median_ratio", type=float, default=0.98)
    p.add_argument("--structure_candidate_dist", type=float, default=0.40)

    # floor field
    p.add_argument("--floor_grid_size", type=float, default=0.40)
    p.add_argument("--floor_low_percentile", type=float, default=8.0)
    p.add_argument("--floor_max_height_above_bias", type=float, default=0.38)
    p.add_argument("--floor_min_rel_height", type=float, default=-0.15)
    p.add_argument("--floor_min_boundary_dist", type=float, default=0.08)

    # structure/field
    p.add_argument("--structure_snap_dist", type=float, default=0.42)
    p.add_argument("--structure_anchor_dist", type=float, default=0.45)
    p.add_argument("--structure_min_height", type=float, default=0.18)
    p.add_argument("--structure_max_height", type=float, default=3.20)
    p.add_argument("--vertical_structure_dist", type=float, default=0.70, help="Extended boundary distance for vertical wall/column cue")
    p.add_argument("--vertical_grid_size", type=float, default=0.18)
    p.add_argument("--vertical_min_points_per_cell", type=int, default=10)
    p.add_argument("--vertical_min_high_points", type=int, default=4)
    p.add_argument("--vertical_min_height", type=float, default=0.25)
    p.add_argument("--vertical_min_z_span", type=float, default=0.55)
    p.add_argument("--anchor_blend_min", type=float, default=0.35, help="Preserve detail for already-close structures")
    p.add_argument("--anchor_blend_max", type=float, default=0.95, help="Stronger correction for structures farther from reference")
    p.add_argument("--anchor_blend_gamma", type=float, default=0.80)
    p.add_argument("--vertical_anchor_boost", type=float, default=1.15)
    p.add_argument("--max_anchor_points", type=int, default=160000)
    p.add_argument("--field_radius", type=float, default=2.50)
    p.add_argument("--field_knn", type=int, default=12)
    p.add_argument("--field_eps", type=float, default=0.05)
    p.add_argument("--field_conf_scale", type=float, default=25.0)
    p.add_argument("--max_xy_field", type=float, default=0.45)

    # Compact reference components such as central columns.  These prevent the wrong-face problem:
    # if VSLAM sees only one side of a compact object, nearest-boundary snapping may align that side to
    # the wrong reference face.  Component correction moves the observed local component coherently.
    p.add_argument("--compact_component_grid", type=float, default=0.12)
    p.add_argument("--compact_component_min_boundary_points", type=int, default=20)
    p.add_argument("--compact_component_min_size", type=float, default=0.18)
    p.add_argument("--compact_component_max_size", type=float, default=1.60)
    p.add_argument("--compact_component_max_area", type=float, default=1.80)
    p.add_argument("--compact_component_max_aspect", type=float, default=3.0)
    p.add_argument("--compact_component_assoc_margin", type=float, default=0.55)
    p.add_argument("--compact_component_min_observed_points", type=int, default=25)
    p.add_argument("--compact_component_max_shift", type=float, default=0.55)

    p.add_argument("--show_3d", action="store_true", help="Open an optional PyVista 3D preview after saving outputs.")
    p.add_argument("--show_3d_max_points", type=int, default=180000)

    return p.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.out_dir)
    xyz, colors = load_scene_npz(args.scene_npz)
    user_labels, anno_meta = load_annotation_npz(args.annotation_npz, len(xyz))
    boundary_xy, occ_xy = load_geometry_npz(args.geometry_npz)

    floor_bias, floor_meta = robust_low_envelope_floor_bias(
        xyz, user_labels, grid_size=args.floor_grid_size, low_percentile=args.floor_low_percentile
    )
    global_stats = estimate_global_similarity_diagnostic(xyz, user_labels, boundary_xy, args)

    # Global transform is diagnostic by default. Apply only if explicitly requested and accepted.
    xyz_work = xyz.copy()
    applied_global = False
    if global_stats.get("accepted", False) and args.apply_global_if_accepted:
        # Recompute exact transform unavailable in stats, intentionally not applied here to keep behavior safe.
        # We keep this hook diagnostic-only to avoid accidental global warping.
        applied_global = False

    disp_field, field_conf, dist_boundary, nearest_idx, structure_target_xy, compact_mask, field_meta = build_local_xy_correction_field(
        xyz_work, user_labels, boundary_xy, floor_bias, args
    )
    labels = classify_points(xyz_work, user_labels, dist_boundary, floor_bias, field_conf, compact_mask, args)

    # This is intentionally not always the nearest raw boundary point.
    # For detail-preserving walls it is a blended structure target; for compact components/columns
    # it is a component-coherent target.  07 uses this as the structure snap target.
    nearest_boundary_xy = structure_target_xy

    out_npz = os.path.join(args.out_dir, "reference_autolabel_points.npz")
    np.savez_compressed(
        out_npz,
        xyz=xyz_work,
        colors=colors,
        user_labels=user_labels,
        labels=labels,
        floor_bias=floor_bias,
        local_xy_displacement=disp_field,
        local_xy_confidence=field_conf,
        dist_to_boundary=dist_boundary,
        nearest_boundary_xy=nearest_boundary_xy,
        structure_target_xy=nearest_boundary_xy,
        compact_component_mask=compact_mask.astype(np.uint8),
        boundary_xy=boundary_xy,
        label_names=np.array([LABELS.get(i, str(i)) for i in range(0, 32)], dtype=object),
        global_refinement_diagnostic=np.array(json.dumps(global_stats), dtype=object),
        field_meta=np.array(json.dumps(field_meta), dtype=object),
        floor_meta=np.array(json.dumps(floor_meta), dtype=object),
    )

    save_ply_xyzrgb(os.path.join(args.out_dir, "reference_autolabel_labels.ply"), xyz_work, label_colors(labels))
    plot_xy_refinement(os.path.join(args.out_dir, "reference_local_xy_field_before_after.png"), xyz_work, colors, labels, boundary_xy, disp_field, field_conf)
    plot_label_preview(os.path.join(args.out_dir, "reference_autolabel_preview.png"), xyz_work, labels)

    counts = {LABELS[k]: int(np.sum(labels == k)) for k in sorted(LABELS.keys())}
    stats = {}
    stats.update(counts)
    stats.update({f"floor_{k}": v for k, v in floor_meta.items()})
    stats.update({f"field_{k}": v for k, v in field_meta.items()})
    for k, v in global_stats.items():
        stats[f"global_{k}"] = v
    stats["applied_global_transform"] = applied_global
    stats["n_points"] = int(len(xyz))
    stats["mean_dist_boundary_wall_auto"] = float(np.mean(dist_boundary[labels == WALL_ID])) if np.any(labels == WALL_ID) else ""
    stats["median_dist_boundary_wall_auto"] = float(np.median(dist_boundary[labels == WALL_ID])) if np.any(labels == WALL_ID) else ""
    write_stats_csv(os.path.join(args.out_dir, "reference_autolabel_stats.csv"), stats)
    with open(os.path.join(args.out_dir, "reference_refinement_diagnostic.json"), "w", encoding="utf-8") as f:
        json.dump({"global": global_stats, "field": field_meta, "floor": floor_meta}, f, indent=2, ensure_ascii=False)

    print(f"Saved: {out_npz}")
    print("Global diagnostic:", global_stats)
    print("Field meta:", field_meta)
    print("Floor meta:", floor_meta)
    print("Class counts:", counts)
    if args.show_3d:
        show_3d_preview(xyz_work, labels, boundary_xy, disp_field, field_conf, args)


if __name__ == "__main__":
    main()
