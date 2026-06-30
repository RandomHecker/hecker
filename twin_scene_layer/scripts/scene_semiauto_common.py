#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Common utilities for Stage 05B: reference-guided semi-automatic RGB scene layer correction.

This module is intentionally self-contained so it can work with NPZ files produced by earlier
scripts even when their internal key names differ slightly.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


LABELS: Dict[int, str] = {
    0: "unlabeled",
    1: "protected_object",      # user-marked object to keep: table/chair/water dispenser/door/etc.
    2: "dynamic_remove",        # people or temporary object to remove from static scene layer
    3: "ceiling_remove",        # sparse ceiling points to remove
    4: "manual_remove",         # other user-marked noise to remove
    5: "manual_floor_hint",     # optional: a few known floor seeds, not required
}
LABEL_IDS = {v: k for k, v in LABELS.items()}

STRUCTURE_UNLABELED = 10
FLOOR_AUTO = 11
WALL_AUTO = 12
COLUMN_AUTO = 13
OTHER_AUTO_KEEP = 14

CORRECTION_STATUS = {
    0: "kept_original",
    1: "removed_user_marked",
    2: "floor_projected_z0",
    3: "structure_xy_projected_z_corrected",
    4: "protected_object_transformed",
    5: "auto_keep_transformed",
}


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def load_npz_xyzrgb(path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Load xyz/colors from a tolerant NPZ schema."""
    data = np.load(path, allow_pickle=True)
    keys = set(data.files)
    if "xyz" in keys:
        xyz = data["xyz"]
    elif "points" in keys:
        xyz = data["points"]
    elif all(k in keys for k in ["x", "y", "z"]):
        xyz = np.column_stack([data["x"], data["y"], data["z"]])
    else:
        raise KeyError(f"Cannot find xyz/points/x,y,z in {path}. Keys: {data.files}")

    if "colors" in keys:
        colors = data["colors"]
    elif "rgb" in keys:
        rgb = data["rgb"]
        if rgb.ndim == 2 and rgb.shape[1] == 3:
            colors = rgb
        else:
            colors = np.zeros((xyz.shape[0], 3), dtype=np.uint8)
    else:
        colors = np.zeros((xyz.shape[0], 3), dtype=np.uint8)

    xyz = np.asarray(xyz, dtype=np.float64)
    colors = np.asarray(colors)
    if colors.dtype != np.uint8:
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    return xyz, colors, {k: data[k] for k in data.files}


def save_npz_xyzrgb(path: str, xyz: np.ndarray, colors: np.ndarray, **extra) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    np.savez_compressed(path, xyz=xyz.astype(np.float32), colors=colors.astype(np.uint8), **extra)


def save_ply_xyzrgb(path: str, xyz: np.ndarray, colors: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    xyz = np.asarray(xyz, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(xyz, colors):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def random_downsample_indices(n: int, max_points: int, seed: int = 7) -> np.ndarray:
    if max_points <= 0 or n <= max_points:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_points, replace=False).astype(np.int64))


def load_geometry_prior(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    prior = {k: data[k] for k in data.files}
    # Robust aliases.
    if "twin_boundary_points" in prior:
        boundary = prior["twin_boundary_points"]
    elif "sample_points" in prior:
        boundary = prior["sample_points"]
    elif "boundary_points" in prior:
        boundary = prior["boundary_points"]
    else:
        raise KeyError(f"No twin_boundary_points/sample_points/boundary_points in {path}. Keys: {data.files}")
    boundary = np.asarray(boundary, dtype=np.float64)
    if boundary.ndim != 2 or boundary.shape[1] < 2:
        raise ValueError("Boundary points must be Nx2 or Nx3.")
    prior["boundary_xy"] = boundary[:, :2]

    if "twin_occ_points" in prior:
        occ = np.asarray(prior["twin_occ_points"], dtype=np.float64)
        prior["occ_xy"] = occ[:, :2]
    else:
        prior["occ_xy"] = prior["boundary_xy"]

    if "bbox_min" in prior and "bbox_max" in prior:
        prior["bbox_min_xy"] = np.asarray(prior["bbox_min"], dtype=np.float64)[:2]
        prior["bbox_max_xy"] = np.asarray(prior["bbox_max"], dtype=np.float64)[:2]
    else:
        b = prior["boundary_xy"]
        prior["bbox_min_xy"] = np.nanmin(b, axis=0)
        prior["bbox_max_xy"] = np.nanmax(b, axis=0)
    return prior


def write_json(path: str, payload: dict) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def robust_local_floor_bias(z_values: np.ndarray, percentile: float = 8.0, fallback: float = 0.0) -> float:
    z_values = np.asarray(z_values, dtype=np.float64)
    z_values = z_values[np.isfinite(z_values)]
    if z_values.size < 10:
        return float(fallback)
    return float(np.percentile(z_values, percentile))


def make_label_colors(labels: np.ndarray) -> np.ndarray:
    palette = {
        0: [170, 170, 170],
        1: [255, 180, 0],
        2: [255, 0, 0],
        3: [130, 0, 255],
        4: [255, 80, 80],
        5: [0, 200, 255],
        10: [120, 120, 120],
        11: [0, 220, 0],
        12: [0, 80, 255],
        13: [0, 160, 255],
        14: [210, 210, 210],
    }
    out = np.zeros((len(labels), 3), dtype=np.uint8)
    for lab in np.unique(labels):
        out[labels == lab] = palette.get(int(lab), [255, 255, 255])
    return out


def save_stats_csv(path: str, rows: Iterable[dict]) -> None:
    import pandas as pd
    ensure_dir(os.path.dirname(path) or ".")
    pd.DataFrame(list(rows)).to_csv(path, index=False)


@dataclass
class ReferenceAlignmentResult:
    scale: float
    translation_xy: np.ndarray
    before_mean: float
    after_mean: float
    before_median: float
    after_median: float
    n_used: int
