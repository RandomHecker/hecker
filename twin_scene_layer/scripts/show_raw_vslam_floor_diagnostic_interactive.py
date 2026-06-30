#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pyvista as pv


COMMON_LABEL_ARRAY_KEYS = [
    "original_labels",
    "labels",
    "semantic_labels",
    "corrected_labels",
    "final_labels",
    "user_labels",
    "class_ids",
]

COMMON_NAME_KEYS = [
    "label_names",
    "class_names",
    "semantic_names",
]

COMMON_MAP_KEYS = [
    "label_ids",
    "label_id_map",
    "label_name_map",
    "class_name_map",
    "id_to_name",
    "label_to_name",
    "name_map",
]

DEFAULT_HIDE_NAMES = [
    "wall_auto",
    "column_auto",
    "ceiling_remove",
]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--pcd", required=True)
    p.add_argument("--label_npz", required=True)

    # Compatible with your command.
    p.add_argument("--out_dir", default="output/raw_vslam_floor_diag")
    p.add_argument("--out_png", default=None)

    p.add_argument("--max_points", type=int, default=450000)
    p.add_argument("--render_points", type=int, default=260000)
    p.add_argument("--point_size", type=float, default=2.2)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--hide_label_names", default=",".join(DEFAULT_HIDE_NAMES))
    p.add_argument("--hide_label_ids", default="")

    p.add_argument("--floor_grid", type=float, default=0.35)
    p.add_argument("--floor_quantile", type=float, default=0.08)

    p.add_argument("--diag_qmin", type=float, default=0.01)
    p.add_argument("--diag_qmax", type=float, default=0.97)
    p.add_argument("--low_height_gamma", type=float, default=0.60)
    p.add_argument("--cmap", default="viridis_r")

    p.add_argument("--background", default="white")
    p.add_argument("--show_rgb", action="store_true")

    p.add_argument("--window_width", type=int, default=1500)
    p.add_argument("--window_height", type=int, default=850)

    return p.parse_args()


def parse_csv_list(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_int_csv(text):
    if not text.strip():
        return []
    return [int(x) for x in parse_csv_list(text)]


def decode_scalar(v):
    if isinstance(v, np.ndarray) and v.shape == ():
        return decode_scalar(v.item())
    if isinstance(v, bytes):
        return v.decode("utf-8")
    return v


def maybe_parse_mapping(v):
    v = decode_scalar(v)

    if isinstance(v, dict):
        out = {}
        for k, val in v.items():
            try:
                out[int(k)] = str(val)
                continue
            except Exception:
                pass

            try:
                out[int(val)] = str(k)
                continue
            except Exception:
                pass

        return out if out else None

    if isinstance(v, (list, tuple, np.ndarray)):
        return {i: str(decode_scalar(item)) for i, item in enumerate(list(v))}

    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None

        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(s)
                return maybe_parse_mapping(parsed)
            except Exception:
                pass

    return None


def read_point_cloud(path, max_points, seed):
    pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points)

    if xyz.size == 0:
        raise RuntimeError(f"Empty point cloud: {path}")

    rgb = np.asarray(pcd.colors)
    if rgb.size == 0:
        rgb = np.full((len(xyz), 3), 0.7, dtype=np.float32)

    if len(xyz) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(xyz), size=max_points, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx]

    return xyz.astype(np.float32), rgb.astype(np.float32)


def load_labels(npz_path, n_points):
    data = np.load(npz_path, allow_pickle=True)

    labels = None
    used_key = None

    for key in COMMON_LABEL_ARRAY_KEYS:
        if key not in data:
            continue

        arr = np.asarray(data[key]).reshape(-1)

        if len(arr) == n_points:
            labels = arr.astype(np.int32)
            used_key = key
            break

    if labels is None:
        shapes = {}
        for key in COMMON_LABEL_ARRAY_KEYS:
            if key in data:
                shapes[key] = list(np.asarray(data[key]).shape)

        raise KeyError(
            f"No label array matching raw point count {n_points}.\n"
            f"Available keys: {list(data.keys())}\n"
            f"Candidate label shapes: {shapes}"
        )

    name_map = {}

    for key in COMMON_MAP_KEYS + COMMON_NAME_KEYS:
        if key not in data:
            continue

        parsed = maybe_parse_mapping(data[key])
        if parsed:
            name_map = parsed
            break

    return labels, name_map, used_key


def build_visible_mask(labels, name_map, hide_names, hide_ids):
    mask = np.ones(len(labels), dtype=bool)

    id_by_name = {str(name): int(idx) for idx, name in name_map.items()}
    matched = {}

    for name in hide_names:
        if name in id_by_name:
            matched[name] = id_by_name[name]

    if matched:
        mask &= ~np.isin(labels, list(matched.values()))

    if hide_ids:
        mask &= ~np.isin(labels, hide_ids)

    return mask, matched


def compute_floor_envelope(xy, z, grid_size, quantile):
    xmin = float(np.min(xy[:, 0]))
    ymin = float(np.min(xy[:, 1]))

    gx = np.floor((xy[:, 0] - xmin) / grid_size).astype(np.int32)
    gy = np.floor((xy[:, 1] - ymin) / grid_size).astype(np.int32)

    keys = gx.astype(np.int64) * 1000003 + gy.astype(np.int64)

    floor_cell = {}
    for key in np.unique(keys):
        zz = z[keys == key]
        floor_cell[int(key)] = float(np.quantile(zz, quantile))

    floor_z = np.empty_like(z)
    for i, key in enumerate(keys):
        floor_z[i] = floor_cell[int(key)]

    return floor_z


def compute_diagnostic_value(xyz, grid_size, quantile, qmin, qmax, gamma):
    z = xyz[:, 2]

    floor_z = compute_floor_envelope(
        xy=xyz[:, :2],
        z=z,
        grid_size=grid_size,
        quantile=quantile,
    )

    dz = z - floor_z

    lo = float(np.quantile(dz, qmin))
    hi = float(np.quantile(dz, qmax))

    if hi <= lo:
        hi = lo + 1e-6

    # 真實高度偏差（m），但做 clipping，讓顏色不要被 outlier 拉壞
    dz_clipped = np.clip(dz, lo, hi).astype(np.float32)

    # 額外保留一個 gamma-enhanced normalized 值，之後如果你還想切回強調低矮區域可再用
    norm = np.clip((dz - lo) / (hi - lo), 0.0, 1.0)
    value_gamma = np.power(norm, gamma).astype(np.float32)

    meta = {
        "z_minus_floor_min": float(np.min(dz)),
        "z_minus_floor_median": float(np.median(dz)),
        "z_minus_floor_max": float(np.max(dz)),
        "clip_low": lo,
        "clip_high": hi,
        "gamma": gamma,
    }

    return dz_clipped, value_gamma, meta


def subsample(xyz, rgb, value, max_points, seed):
    if len(xyz) <= max_points:
        return xyz, rgb, value

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), size=max_points, replace=False)

    return xyz[idx], rgb[idx], value[idx]


def add_bounds(plotter):
    plotter.show_bounds(
        grid=None,
        location="outer",
        ticks="outside",
        font_size=11,
        n_xlabels=5,
        n_ylabels=5,
        n_zlabels=5,
        xtitle="X (m)",
        ytitle="Y (m)",
        ztitle="Z (m)",
        use_2d=False,
        corner_factor=0.5,
    )


def set_initial_camera(plotter, bounds):
    xmin, xmax, ymin, ymax, zmin, zmax = bounds

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    cz = 0.5 * (zmin + zmax)

    dx = max(xmax - xmin, 1e-6)
    dy = max(ymax - ymin, 1e-6)
    dz = max(zmax - zmin, 1e-6)

    scale = max(dx, dy, dz)

    # 再拉遠一點，避免一開始超出視窗
    pos = (xmin - 1.75 * scale, cy, cz + 0.22 * scale)
    focal = (cx, cy, cz)
    viewup = (0, 0, 1)

    plotter.camera_position = [pos, focal, viewup]
    plotter.camera.zoom(1.28)


def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_png is None:
        out_png = out_dir / "raw_vslam_interactive_screenshot.png"
    else:
        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)

    print("Loading raw VSLAM point cloud...")
    xyz, rgb = read_point_cloud(args.pcd, args.max_points, args.seed)
    print(f"Loaded raw points: {len(xyz)}")

    print("Loading labels...")
    labels, name_map, used_key = load_labels(args.label_npz, len(xyz))
    print(f"Label key used: {used_key}")
    print(f"Detected label map: {name_map}")

    hide_names = parse_csv_list(args.hide_label_names)
    hide_ids = parse_int_csv(args.hide_label_ids)

    visible_mask, matched = build_visible_mask(
        labels=labels,
        name_map=name_map,
        hide_names=hide_names,
        hide_ids=hide_ids,
    )

    print(f"Hide names: {hide_names}")
    print(f"Matched hidden ids: {matched}")
    print(f"Visible points: {int(np.sum(visible_mask))}")
    print(f"Removed points: {int(len(visible_mask) - np.sum(visible_mask))}")

    xyz_vis = xyz[visible_mask]
    rgb_vis = rgb[visible_mask]

    print("Computing height diagnostic...")
    diagnostic_m, diagnostic_gamma, meta = compute_diagnostic_value(
        xyz=xyz_vis,
        grid_size=args.floor_grid,
        quantile=args.floor_quantile,
        qmin=args.diag_qmin,
        qmax=args.diag_qmax,
        gamma=args.low_height_gamma,
    )

    print("Diagnostic meta:")
    for k, v in meta.items():
        print(f"  {k}: {v}")

    xyz_r, rgb_r, diag_r_m = subsample(
        xyz_vis,
        rgb_vis,
        diagnostic_m,
        args.render_points,
        args.seed + 1,
    )

    print(f"Rendered points: {len(xyz_r)}")

    cloud = pv.PolyData(xyz_r)

    plotter = pv.Plotter(window_size=(args.window_width, args.window_height))
    plotter.set_background(args.background)

    if args.show_rgb:
        cloud["rgb"] = (np.clip(rgb_r, 0.0, 1.0) * 255.0).astype(np.uint8)
        plotter.add_mesh(
            cloud,
            scalars="rgb",
            rgb=True,
            point_size=args.point_size,
            render_points_as_spheres=True,
        )
    else:
        cloud["raw_scene_height_deviation_m"] = diag_r_m

        scalar_bar_args = {
            "title": "",
            "vertical": False,
            "position_x": 0.14,
            "position_y": 0.10,
            "width": 0.72,
            "height": 0.055,
            "fmt": "%.2f",
            "title_font_size": 1,
            "label_font_size": 12,
            "n_labels": 5,
            "color": "black",
        }

        plotter.add_mesh(
            cloud,
            scalars="raw_scene_height_deviation_m",
            cmap=args.cmap,
            clim=[meta["clip_low"], meta["clip_high"]],
            point_size=args.point_size,
            render_points_as_spheres=True,
            scalar_bar_args=scalar_bar_args,
        )

        plotter.add_text(
            "Raw Scene Height Deviation (m)",
            position=(0.42, 0.045),
            font_size=8,
            color="black",
            viewport=True,
        )

    add_bounds(plotter)
    set_initial_camera(plotter, cloud.bounds)

    def save_screenshot():
        plotter.screenshot(str(out_png))
        print(f"Saved screenshot: {out_png}")

    plotter.add_key_event("s", save_screenshot)

    print("")
    print("Interactive controls:")
    print("  Mouse left drag   : rotate")
    print("  Mouse middle drag : pan")
    print("  Mouse wheel       : zoom")
    print("  Press s           : save screenshot")
    print("  Press q           : close window")
    print("")

    plotter.show()


if __name__ == "__main__":
    main()