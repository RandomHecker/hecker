#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_evaluate_scene_layer_before_after_v4_label_ids_json_fixed.py

Evaluate VSLAM scene-layer correction using before/after metrics.

This version fixes count-mismatch and label_ids JSON mapping issues:
  before = output/06_reference_autolabel/reference_autolabel_points.npz
  after  = output/07_reference_correction/vslam_reference_corrected_points.npz

In Stage 07, removed points are usually dropped from the final xyz, so before and
after point counts are different. However, the Stage 07 NPZ normally stores:
  original_xyz, original_labels, keep_mask, corrected_full_xyz
This script automatically uses those fields to create a paired before/after
comparison when --label_source after is requested.

Recommended command:
  python scripts/09_evaluate_scene_layer_before_after.py \
    --before_scene_npz output/06_reference_autolabel/reference_autolabel_points.npz \
    --after_scene_npz output/07_reference_correction/vslam_reference_corrected_points.npz \
    --geometry_npz output/04_geometry_filter/static_geometry_prior.npz \
    --out_dir output/09_scene_layer_evaluation_before_after \
    --label_source after

Outputs:
  scene_layer_before_metrics.csv
  scene_layer_after_metrics.csv
  scene_layer_before_after_summary.csv
  scene_layer_before_after_preview.png
  before_scene_layer_evaluation_labels.ply
  after_scene_layer_evaluation_labels.ply
  scene_layer_before_after_meta.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree


# -----------------------------
# Label convention
# -----------------------------

DEFAULT_LABEL_IDS = {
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

OLD_LABEL_IDS = {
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

LABEL_COLORS = {
    0: (150, 150, 150),
    1: (255, 165, 0),     # protected object
    2: (255, 0, 0),       # dynamic remove
    3: (170, 0, 255),     # ceiling remove
    4: (60, 60, 60),      # manual remove
    5: (80, 220, 80),
    6: (40, 100, 255),
    7: (0, 200, 255),
    8: (180, 180, 180),
    10: (80, 220, 80),    # floor
    11: (40, 100, 255),   # wall
    12: (0, 200, 255),    # column
    13: (180, 180, 180),  # other keep
}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def npz_get(data: np.lib.npyio.NpzFile, keys, default=None):
    for k in keys:
        if k in data:
            return data[k]
    return default


def decode_label_ids(data: np.lib.npyio.NpzFile, labels: np.ndarray) -> Dict[str, int]:
    """Recover semantic label mapping robustly.

    Important: `label_names` is only an ordered name list in some 07 files, not an id map.
    In the user's current file, label_names has length 9, so indexing it would incorrectly map
    floor_auto=5, wall_auto=6, column_auto=7. The real mapping is stored in `label_ids` as
    a JSON object. Therefore priority is:
      1. label_ids JSON/dict object if available.
      2. infer new vs old mapping from actual label values.
      3. only use label_names indexing when actual labels also contain those ids and no better map exists.
    """
    ids = DEFAULT_LABEL_IDS.copy()

    # 1) Highest priority: explicit JSON/dict mapping saved by Stage 07.
    label_ids_raw = npz_get(data, ["label_ids", "label_id_mapping", "label_map"])
    if label_ids_raw is not None:
        try:
            obj = np.asarray(label_ids_raw, dtype=object).item()
            if isinstance(obj, bytes):
                obj = obj.decode("utf-8", errors="ignore")
            if isinstance(obj, str):
                obj = json.loads(obj)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ids:
                        ids[k] = int(v)
                return ids
        except Exception:
            pass

    present = set(np.unique(labels).astype(int).tolist())
    has_new = any(v in present for v in [10, 11, 12, 13])
    has_old = any(v in present for v in [5, 6, 7, 8])

    # 2) Infer from actual labels.
    if has_new and not has_old:
        return DEFAULT_LABEL_IDS.copy()
    if has_old and not has_new:
        return OLD_LABEL_IDS.copy()

    # 3) Last resort: label_names indexing, only if it matches labels actually present.
    names_raw = npz_get(data, ["label_names", "class_names", "label_name_array"])
    if names_raw is not None:
        try:
            candidate = ids.copy()
            names = np.asarray(names_raw, dtype=object).reshape(-1)
            for i, v in enumerate(names):
                if isinstance(v, bytes):
                    name = v.decode("utf-8", errors="ignore")
                else:
                    name = str(v)
                name = name.strip()
                if name in candidate:
                    candidate[name] = int(i)
            auto_ids = [candidate.get("floor_auto"), candidate.get("wall_auto"), candidate.get("column_auto")]
            if any(int(v) in present for v in auto_ids if v is not None):
                return candidate
        except Exception:
            pass

    return ids


def load_layer_npz(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())

    xyz = npz_get(data, ["xyz", "points", "points_xyz", "corrected_xyz"])
    if xyz is None:
        raise KeyError(f"Cannot find xyz/points in {path}; keys={keys}")
    xyz = np.asarray(xyz, dtype=np.float64)

    colors = npz_get(data, ["colors", "rgb", "rgbs"])
    if colors is None:
        colors = np.full((len(xyz), 3), 180, dtype=np.uint8)
    colors = np.asarray(colors)
    if colors.dtype != np.uint8:
        if np.nanmax(colors) <= 1.0:
            colors = colors * 255.0
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    if colors.ndim == 1:
        colors = np.repeat(colors[:, None], 3, axis=1).astype(np.uint8)

    labels = npz_get(data, ["labels", "semantic_labels", "auto_labels", "label_ids", "user_labels"])
    if labels is None:
        labels = np.zeros(len(xyz), dtype=np.int32)
    labels = np.asarray(labels).astype(np.int32).reshape(-1)
    if len(labels) != len(xyz):
        # Stage 07 can store full original labels but only kept xyz; keep robust.
        labels = labels[:len(xyz)] if len(labels) > len(xyz) else np.pad(labels, (0, len(xyz) - len(labels)), constant_values=0)

    label_ids = decode_label_ids(data, labels)

    return {
        "path": str(path),
        "data": data,
        "keys": keys,
        "xyz": xyz,
        "colors": colors,
        "labels": labels,
        "label_ids": label_ids,
    }


def load_geometry_npz(path: str | Path) -> Dict[str, Any]:
    """Load geometry prior boundary points robustly.

    Different versions of 04_build_twin_map_geometry_prior.py used different key names.
    Recent files may contain:
      - twin_boundary_points
      - twin_occ_points
      - sample_points
    Older files may contain:
      - boundary_xy
      - boundary_points

    For this evaluation, we need the final twin/reference boundary in XY.
    The preferred key is twin_boundary_points when boundary_xy is absent.
    """
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())

    boundary_xy = npz_get(data, [
        "boundary_xy",
        "twin_boundary_xy",
        "reference_boundary_xy",
        "static_boundary_xy",
        "map_boundary_xy",
        "boundary_points",
        "twin_boundary_points",
        "sample_points",
    ])

    if boundary_xy is None:
        raise KeyError(
            f"Cannot find usable boundary points in {path}; keys={keys}. "
            "Expected one of boundary_xy, twin_boundary_points, boundary_points, or sample_points."
        )

    boundary_xy = np.asarray(boundary_xy, dtype=np.float64)
    if boundary_xy.ndim != 2 or boundary_xy.shape[1] < 2:
        raise ValueError(f"Boundary array has invalid shape {boundary_xy.shape} in {path}")

    boundary_xy = boundary_xy[:, :2]
    valid = np.isfinite(boundary_xy).all(axis=1)
    boundary_xy = boundary_xy[valid]

    if len(boundary_xy) == 0:
        raise ValueError(f"No valid boundary points loaded from {path}; keys={keys}")

    return {"boundary_xy": boundary_xy, "keys": keys}


def label_to_colors(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).astype(int)
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    colors[:] = np.array((80, 80, 80), dtype=np.uint8)
    for lab, rgb in LABEL_COLORS.items():
        colors[labels == lab] = np.array(rgb, dtype=np.uint8)
    return colors


def write_ply_xyzrgb(path: str | Path, xyz: np.ndarray, rgb: np.ndarray):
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


def write_csv_dict(path: str | Path, d: Dict[str, Any]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in d.items():
            w.writerow([k, v])


def write_summary_csv(path: str | Path, before: Dict[str, Any], after: Dict[str, Any]):
    keys = sorted(set(before.keys()) | set(after.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "before", "after", "delta_after_minus_before", "improvement_percent"])
        for k in keys:
            b = before.get(k, "")
            a = after.get(k, "")
            delta = ""
            imp = ""
            try:
                bf = float(b)
                af = float(a)
                delta_f = af - bf
                delta = delta_f
                # Lower-is-better metrics use positive improvement when they decrease.
                if abs(bf) > 1e-12:
                    if any(token in k for token in ["dist", "abs_z", "max", "mean", "median", "p90", "p95"]):
                        imp = (bf - af) / abs(bf) * 100.0
                    elif "ratio" in k:
                        imp = (af - bf) / abs(bf) * 100.0
            except Exception:
                pass
            w.writerow([k, b, a, delta, imp])


def safe_stats(arr: np.ndarray, prefix: str) -> Dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float64)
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


def label_count_dict(labels: np.ndarray, label_ids: Dict[str, int]) -> Dict[str, Any]:
    out = {}
    for name, lab in label_ids.items():
        out[f"label_count_{name}"] = int(np.sum(labels == int(lab)))
    return out


def compute_metrics(xyz: np.ndarray, labels: np.ndarray, label_ids: Dict[str, int], boundary_xy: np.ndarray, label_prefix="") -> Tuple[Dict[str, Any], np.ndarray]:
    tree = cKDTree(boundary_xy)
    dist, _ = tree.query(xyz[:, :2], k=1, workers=-1)

    floor_label = int(label_ids.get("floor_auto", 10))
    wall_label = int(label_ids.get("wall_auto", 11))
    column_label = int(label_ids.get("column_auto", 12))

    floor_mask = labels == floor_label
    struct_mask = (labels == wall_label) | (labels == column_label)
    keep_mask = labels >= 0

    metrics: Dict[str, Any] = {
        "scene_points": int(len(xyz)),
        "boundary_points": int(len(boundary_xy)),
        "floor_label": floor_label,
        "wall_label": wall_label,
        "column_label": column_label,
    }
    metrics.update(label_count_dict(labels, label_ids))
    metrics.update(safe_stats(np.abs(xyz[floor_mask, 2]), "floor_abs_z"))
    metrics.update(safe_stats(dist[struct_mask], "structure_xy_dist_to_boundary"))
    metrics.update(safe_stats(dist[keep_mask], "all_xy_dist_to_boundary"))
    metrics["floor_ratio_abs_z_le_0_03"] = float(np.mean(np.abs(xyz[floor_mask, 2]) <= 0.03)) if np.any(floor_mask) else 0.0
    metrics["floor_ratio_abs_z_le_0_05"] = float(np.mean(np.abs(xyz[floor_mask, 2]) <= 0.05)) if np.any(floor_mask) else 0.0
    metrics["structure_ratio_dist_le_0_05"] = float(np.mean(dist[struct_mask] <= 0.05)) if np.any(struct_mask) else 0.0
    metrics["structure_ratio_dist_le_0_10"] = float(np.mean(dist[struct_mask] <= 0.10)) if np.any(struct_mask) else 0.0
    metrics["structure_ratio_dist_le_0_20"] = float(np.mean(dist[struct_mask] <= 0.20)) if np.any(struct_mask) else 0.0
    return metrics, dist


def stage07_paired_from_after(before_layer: Dict[str, Any], after_layer: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], str]:
    """Return paired before/after arrays using Stage 07 metadata when point counts differ."""
    ad = after_layer["data"]
    keys = after_layer["keys"]

    original_xyz = npz_get(ad, ["original_xyz", "xyz_before", "before_xyz"])
    keep_mask = npz_get(ad, ["keep_mask", "kept_mask"])
    labels_after = after_layer["labels"]
    after_xyz = after_layer["xyz"]

    if original_xyz is not None and keep_mask is not None:
        original_xyz = np.asarray(original_xyz, dtype=np.float64)
        keep_mask = np.asarray(keep_mask).astype(bool).reshape(-1)
        if len(original_xyz) == len(keep_mask) and int(np.sum(keep_mask)) == len(after_xyz):
            before_xyz = original_xyz[keep_mask]
            labels = labels_after
            colors = after_layer["colors"]
            return before_xyz, after_xyz, labels, colors, after_layer["label_ids"], "paired_from_after_original_xyz_keep_mask"

    # Another common Stage 07 output: corrected_full_xyz same length as before + keep_mask.
    corrected_full = npz_get(ad, ["corrected_full_xyz", "corrected_full_points"])
    if original_xyz is not None and corrected_full is not None and keep_mask is not None:
        original_xyz = np.asarray(original_xyz, dtype=np.float64)
        corrected_full = np.asarray(corrected_full, dtype=np.float64)
        keep_mask = np.asarray(keep_mask).astype(bool).reshape(-1)
        if len(original_xyz) == len(corrected_full) == len(keep_mask):
            before_xyz = original_xyz[keep_mask]
            after_xyz2 = corrected_full[keep_mask]
            labels = labels_after if len(labels_after) == len(after_xyz2) else after_layer["labels"][:len(after_xyz2)]
            colors = after_layer["colors"] if len(after_layer["colors"]) == len(after_xyz2) else np.full((len(after_xyz2), 3), 180, dtype=np.uint8)
            return before_xyz, after_xyz2, labels, colors, after_layer["label_ids"], "paired_from_after_corrected_full_xyz_keep_mask"

    raise ValueError(
        "Before/after point counts differ, and Stage 07 metadata could not be used.\n"
        f"after keys={keys}\n"
        "Expected fields such as original_xyz and keep_mask.\n"
        "Use --label_source each for distribution-level comparison, or evaluate the Stage 07 NPZ directly."
    )


def resolve_comparison(before_layer: Dict[str, Any], after_layer: Dict[str, Any], label_source: str):
    bx = before_layer["xyz"]
    ax = after_layer["xyz"]

    if label_source == "each":
        return {
            "mode": "distribution_each_labels",
            "before_xyz": bx,
            "after_xyz": ax,
            "before_labels": before_layer["labels"],
            "after_labels": after_layer["labels"],
            "before_label_ids": before_layer["label_ids"],
            "after_label_ids": after_layer["label_ids"],
            "before_colors": before_layer["colors"],
            "after_colors": after_layer["colors"],
        }

    if len(bx) == len(ax):
        if label_source == "after":
            labels = after_layer["labels"]
            label_ids = after_layer["label_ids"]
        elif label_source == "before":
            labels = before_layer["labels"]
            label_ids = before_layer["label_ids"]
        else:
            raise ValueError(f"Unknown label_source: {label_source}")
        return {
            "mode": f"paired_same_count_{label_source}_labels",
            "before_xyz": bx,
            "after_xyz": ax,
            "before_labels": labels,
            "after_labels": labels,
            "before_label_ids": label_ids,
            "after_label_ids": label_ids,
            "before_colors": before_layer["colors"],
            "after_colors": after_layer["colors"],
        }

    if label_source == "after":
        before_xyz, after_xyz, labels, colors, label_ids, mode = stage07_paired_from_after(before_layer, after_layer)
        return {
            "mode": mode,
            "before_xyz": before_xyz,
            "after_xyz": after_xyz,
            "before_labels": labels,
            "after_labels": labels,
            "before_label_ids": label_ids,
            "after_label_ids": label_ids,
            "before_colors": colors,
            "after_colors": colors,
        }

    raise ValueError(
        f"label_source='{label_source}' requires equal point counts unless --label_source after can use Stage 07 metadata.\n"
        f"before points={len(bx)}, after points={len(ax)}.\n"
        "Use --label_source each for separate distribution-level evaluation."
    )


def plot_before_after(path: str | Path, before_xyz: np.ndarray, after_xyz: np.ndarray, labels: np.ndarray,
                      boundary_xy: np.ndarray, dist_before: np.ndarray, dist_after: np.ndarray,
                      label_ids: Dict[str, int]):
    max_points = 160000
    idx = np.arange(len(after_xyz))
    if len(idx) > max_points:
        rng = np.random.default_rng(31)
        idx = rng.choice(idx, max_points, replace=False)
    b = before_xyz[idx]
    a = after_xyz[idx]
    lab = labels[idx]
    labc = label_to_colors(lab) / 255.0
    step = max(len(boundary_xy) // 50000, 1)
    bd = boundary_xy[::step]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    axes[0, 0].scatter(b[:, 0], b[:, 1], c=labc, s=1)
    axes[0, 0].scatter(bd[:, 0], bd[:, 1], c="k", s=0.2, alpha=0.35)
    axes[0, 0].set_title("Before labels + twin boundary")

    axes[0, 1].scatter(a[:, 0], a[:, 1], c=labc, s=1)
    axes[0, 1].scatter(bd[:, 0], bd[:, 1], c="k", s=0.2, alpha=0.35)
    axes[0, 1].set_title("After labels + twin boundary")

    dz = after_xyz[:, 2] - before_xyz[:, 2]
    sc = axes[0, 2].scatter(a[:, 0], a[:, 1], c=np.clip(dz[idx], -0.8, 0.8), s=1, cmap="coolwarm")
    axes[0, 2].set_title("Z correction, clipped ±0.8 m")
    plt.colorbar(sc, ax=axes[0, 2], label="m")

    zmin = min(np.percentile(before_xyz[:, 2], 1), np.percentile(after_xyz[:, 2], 1), 0.0)
    zmax = max(np.percentile(before_xyz[:, 2], 99), np.percentile(after_xyz[:, 2], 99), 1.5)
    sc1 = axes[1, 0].scatter(b[:, 0], b[:, 1], c=b[:, 2], s=1, cmap="viridis", vmin=zmin, vmax=zmax)
    axes[1, 0].set_title("Before height")
    plt.colorbar(sc1, ax=axes[1, 0], label="z (m)")

    sc2 = axes[1, 1].scatter(a[:, 0], a[:, 1], c=a[:, 2], s=1, cmap="viridis", vmin=zmin, vmax=zmax)
    axes[1, 1].set_title("After height")
    plt.colorbar(sc2, ax=axes[1, 1], label="z (m)")

    delta_dist = dist_after - dist_before
    sc3 = axes[1, 2].scatter(a[:, 0], a[:, 1], c=np.clip(delta_dist[idx], -0.5, 0.5), s=1, cmap="coolwarm")
    axes[1, 2].set_title("Boundary distance change, after-before")
    plt.colorbar(sc3, ax=axes[1, 2], label="m")

    for ax in axes.ravel():
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before_scene_npz", default=None)
    ap.add_argument("--after_scene_npz", default=None)
    ap.add_argument("--scene_npz", default=None, help="Single-scene compatibility mode.")
    ap.add_argument("--geometry_npz", default="output/04_geometry_filter/static_geometry_prior.npz")
    ap.add_argument("--out_dir", default="output/09_scene_layer_evaluation_before_after")
    ap.add_argument("--label_source", choices=["after", "before", "each"], default="after")
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    geom = load_geometry_npz(args.geometry_npz)
    boundary_xy = geom["boundary_xy"]

    # Single-scene compatibility mode.
    if args.scene_npz and not args.before_scene_npz and not args.after_scene_npz:
        layer = load_layer_npz(args.scene_npz)
        metrics, dist = compute_metrics(layer["xyz"], layer["labels"], layer["label_ids"], boundary_xy)
        write_csv_dict(out / "scene_layer_evaluation_metrics.csv", metrics)
        write_ply_xyzrgb(out / "scene_layer_evaluation_labels.ply", layer["xyz"], label_to_colors(layer["labels"]))
        print(f"Saved single-scene evaluation to {out}")
        print(metrics)
        return

    if not args.before_scene_npz or not args.after_scene_npz:
        raise ValueError("Please provide --before_scene_npz and --after_scene_npz, or use --scene_npz for single-scene mode.")

    before_layer = load_layer_npz(args.before_scene_npz)
    after_layer = load_layer_npz(args.after_scene_npz)
    comp = resolve_comparison(before_layer, after_layer, args.label_source)

    before_metrics, dist_before = compute_metrics(
        comp["before_xyz"], comp["before_labels"], comp["before_label_ids"], boundary_xy
    )
    after_metrics, dist_after = compute_metrics(
        comp["after_xyz"], comp["after_labels"], comp["after_label_ids"], boundary_xy
    )

    before_metrics["evaluation_mode"] = comp["mode"]
    after_metrics["evaluation_mode"] = comp["mode"]
    before_metrics["source_npz"] = str(args.before_scene_npz)
    after_metrics["source_npz"] = str(args.after_scene_npz)

    write_csv_dict(out / "scene_layer_before_metrics.csv", before_metrics)
    write_csv_dict(out / "scene_layer_after_metrics.csv", after_metrics)
    write_summary_csv(out / "scene_layer_before_after_summary.csv", before_metrics, after_metrics)

    write_ply_xyzrgb(out / "before_scene_layer_evaluation_labels.ply", comp["before_xyz"], label_to_colors(comp["before_labels"]))
    write_ply_xyzrgb(out / "after_scene_layer_evaluation_labels.ply", comp["after_xyz"], label_to_colors(comp["after_labels"]))

    plot_before_after(
        out / "scene_layer_before_after_preview.png",
        comp["before_xyz"], comp["after_xyz"], comp["after_labels"],
        boundary_xy, dist_before, dist_after, comp["after_label_ids"]
    )

    meta = {
        "mode": comp["mode"],
        "before_scene_npz": str(args.before_scene_npz),
        "after_scene_npz": str(args.after_scene_npz),
        "geometry_npz": str(args.geometry_npz),
        "label_source": args.label_source,
        "before_points_loaded": int(len(before_layer["xyz"])),
        "after_points_loaded": int(len(after_layer["xyz"])),
        "before_points_evaluated": int(len(comp["before_xyz"])),
        "after_points_evaluated": int(len(comp["after_xyz"])),
        "before_keys": before_layer["keys"],
        "after_keys": after_layer["keys"],
        "before_label_ids": before_layer["label_ids"],
        "after_label_ids": after_layer["label_ids"],
    }
    with open(out / "scene_layer_before_after_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Saved before/after evaluation to {out}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
