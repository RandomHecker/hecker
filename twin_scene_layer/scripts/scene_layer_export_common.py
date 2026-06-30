#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common utilities for final RGB scene-layer export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np


DEFAULT_LABEL_NAMES = {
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

DEFAULT_LABEL_COLORS = {
    0: (180, 180, 180),
    1: (255, 165, 0),
    2: (255, 0, 0),
    3: (160, 80, 255),
    4: (80, 80, 80),
    10: (80, 220, 80),
    11: (0, 80, 255),
    12: (0, 200, 255),
    13: (30, 30, 30),
}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_npz_dict(path: str | Path) -> Dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def decode_label_names(raw: Any) -> Dict[int, str]:
    if raw is None:
        return dict(DEFAULT_LABEL_NAMES)
    try:
        obj = raw.item() if hasattr(raw, "item") else raw
    except Exception:
        obj = raw
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            try:
                out[int(k)] = str(v)
            except Exception:
                pass
        if out:
            return out
    return dict(DEFAULT_LABEL_NAMES)


def load_point_layer(path: str | Path) -> Dict[str, Any]:
    d = _read_npz_dict(path)
    if "xyz" not in d:
        raise KeyError(f"Cannot find xyz in {path}; keys={list(d.keys())}")
    xyz = np.asarray(d["xyz"], dtype=np.float32)
    colors = None
    for key in ("colors", "rgb", "color"):
        if key in d:
            colors = np.asarray(d[key])
            break
    if colors is None:
        colors = np.full((len(xyz), 3), 180, dtype=np.uint8)
    colors = np.asarray(colors)
    if colors.dtype != np.uint8:
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    labels = None
    for key in ("labels", "semantic_labels", "label_ids", "user_labels"):
        if key in d:
            labels = np.asarray(d[key]).astype(np.int32)
            break
    if labels is None:
        labels = np.zeros(len(xyz), dtype=np.int32)
    label_names = decode_label_names(d.get("label_names", None))
    return {"xyz": xyz, "colors": colors, "labels": labels, "label_names": label_names, "raw": d}


def load_geometry_prior(path: str | Path) -> Dict[str, np.ndarray]:
    d = _read_npz_dict(path)
    boundary = None
    for key in ("twin_boundary_points", "sample_points", "boundary_points"):
        if key in d:
            arr = np.asarray(d[key])
            if arr.ndim == 2 and arr.shape[1] >= 2:
                boundary = arr[:, :2].astype(np.float32)
                break
    occ = None
    for key in ("twin_occ_points", "occupied_points", "occ_points"):
        if key in d:
            arr = np.asarray(d[key])
            if arr.ndim == 2 and arr.shape[1] >= 2:
                occ = arr[:, :2].astype(np.float32)
                break
    if boundary is None:
        raise KeyError(f"Cannot find boundary points in {path}; keys={list(d.keys())}")
    return {"boundary_xy": boundary, "occupied_xy": occ if occ is not None else boundary, "raw": d}


def label_to_colors(labels: np.ndarray) -> np.ndarray:
    out = np.zeros((len(labels), 3), dtype=np.uint8)
    for lab in np.unique(labels):
        out[labels == lab] = DEFAULT_LABEL_COLORS.get(int(lab), (200, 200, 200))
    return out


def write_ply_xyzrgb(path: str | Path, xyz: np.ndarray, colors: np.ndarray) -> None:
    path = Path(path)
    xyz = np.asarray(xyz, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if len(xyz) != len(colors):
        raise ValueError("xyz and colors length mismatch")
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(xyz, colors):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def write_csv_dict(path: str | Path, data: Dict[str, Any]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in data.items():
            if isinstance(v, (dict, list, tuple)):
                v = json.dumps(v, ensure_ascii=False)
            w.writerow([k, v])


def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def downsample_indices(n: int, max_points: int = 250000, seed: int = 7) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def label_count_dict(labels: np.ndarray, label_names: Dict[int, str] | None = None) -> Dict[str, int]:
    label_names = label_names or DEFAULT_LABEL_NAMES
    out = {}
    for lab in sorted(np.unique(labels).astype(int).tolist()):
        name = label_names.get(lab, f"label_{lab}")
        out[f"label_count_{name}"] = int(np.sum(labels == lab))
    return out
