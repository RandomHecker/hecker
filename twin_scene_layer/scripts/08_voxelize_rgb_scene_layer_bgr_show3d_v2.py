#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Voxelize corrected RGB scene layer.

Input is the corrected output from 07. Output is a lightweight RGB/semantic scene layer.

Added:
- --color_order rgb|bgr
  Applies the same RGB/BGR channel order to the final RGB PLY and the optional
  --show_3d RGB viewer. Use bgr if orange/brown appears blue.
- --ply_color_order rgb|bgr
  Backward-compatible alias for --color_order.
- --show_3d
  Opens an interactive PyVista RGB point-cloud viewer after saving outputs.
  The viewer uses the same corrected color order as the RGB PLY.
  Rotate/pan/zoom freely and press "s" to save screenshots.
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


def convert_color_order(colors: np.ndarray, color_order: str = "rgb") -> np.ndarray:
    """Return colors in the requested channel order.

    Internally this script keeps colors as RGB.  When color_order='bgr', the
    returned array swaps red and blue channels before writing/previewing.
    """
    colors = np.asarray(colors, dtype=np.uint8)
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError(f"Expected colors with shape (N, 3), got {colors.shape}")

    if color_order == "rgb":
        return colors

    if color_order == "bgr":
        return colors[:, [2, 1, 0]].copy()

    raise ValueError(f"Unsupported color_order: {color_order}. Use 'rgb' or 'bgr'.")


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
    axes[0].scatter(pts[:, 0], pts[:, 1], c=rgb, s=1)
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


def show_3d_rgb_viewer(
    xyz: np.ndarray,
    colors: np.ndarray,
    out_dir: Path,
    *,
    color_order: str = "rgb",
    max_points: int = 250000,
    point_size: float = 3.0,
    background: str = "white",
    screenshot_scale: int = 2,
) -> None:
    """Open an interactive PyVista RGB point-cloud viewer.

    Controls:
    - Mouse: rotate / pan / zoom
    - s: save screenshot and camera pose
    - q or close window: exit viewer
    """
    try:
        import json
        import pyvista as pv
    except Exception as exc:
        print(f"[show_3d] PyVista is not available: {exc}")
        print("[show_3d] Install with: pip install pyvista vtk")
        return

    xyz = np.asarray(xyz, dtype=np.float32)
    colors = convert_color_order(np.asarray(colors, dtype=np.uint8), color_order)

    if len(xyz) == 0:
        print("[show_3d] Empty point cloud. Nothing to show.")
        return

    idx = np.arange(len(xyz))
    if len(idx) > int(max_points):
        rng = np.random.default_rng(88)
        idx = np.sort(rng.choice(idx, size=int(max_points), replace=False))

    pts = xyz[idx]
    rgb = colors[idx]

    cloud = pv.PolyData(pts)
    cloud["RGB"] = rgb

    plotter = pv.Plotter(
        window_size=(1600, 1000),
        title=f"Voxelized RGB Scene Layer ({color_order.upper()} display)",
    )
    plotter.set_background(background)
    plotter.add_points(
        cloud,
        scalars="RGB",
        rgb=True,
        point_size=float(point_size),
        render_points_as_spheres=True,
    )
    plotter.add_axes()
    plotter.show_grid()
    plotter.add_text(
        f"Voxelized RGB Scene Layer ({color_order.upper()} display) | Mouse: rotate / pan / zoom | s: save screenshot | q: quit",
        position="upper_left",
        font_size=10,
        color="black" if background.lower() in ("white", "lightgray", "grey", "gray") else "white",
    )

    screenshot_dir = Path(out_dir) / "show_3d_screenshots"
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    counter = {"idx": 0}

    def save_camera_json(path: Path) -> None:
        camera = plotter.camera
        data = {
            "position": list(camera.position),
            "focal_point": list(camera.focal_point),
            "view_up": list(camera.up),
            "clipping_range": list(camera.clipping_range),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def save_screenshot_callback() -> None:
        counter["idx"] += 1
        i = counter["idx"]
        image_path = screenshot_dir / f"voxelized_rgb_view_{i:03d}.png"
        camera_path = screenshot_dir / f"voxelized_rgb_view_{i:03d}_camera.json"
        plotter.screenshot(
            str(image_path),
            scale=int(screenshot_scale),
            transparent_background=False,
        )
        save_camera_json(camera_path)
        print(f"[SAVE] Screenshot saved: {image_path}")
        print(f"[SAVE] Camera pose saved: {camera_path}")

    plotter.add_key_event("s", save_screenshot_callback)
    plotter.view_isometric()
    plotter.camera.zoom(1.10)

    print("[INFO] 3D viewer opened.")
    print("[INFO] Press 's' to save the current view.")
    print("[INFO] Press 'q' or close the window to exit.")
    plotter.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_npz", default="output/07_reference_correction/vslam_reference_corrected_points.npz")
    ap.add_argument("--out_dir", default="output/08_voxel_scene_layer")
    ap.add_argument("--voxel_size", type=float, default=0.05)
    ap.add_argument("--min_points", type=int, default=1)

    ap.add_argument(
        "--color_order",
        choices=["rgb", "bgr"],
        default="bgr",
        help=(
            "Color channel order used for both rgb_scene_layer_voxelized_rgb.ply "
            "and the optional --show_3d viewer. Use 'bgr' if orange/brown appears blue."
        ),
    )
    ap.add_argument(
        "--ply_color_order",
        choices=["rgb", "bgr"],
        default=None,
        help=(
            "Backward-compatible alias. If set, it overrides --color_order for both "
            "the RGB PLY and --show_3d viewer."
        ),
    )
    ap.add_argument(
        "--show_3d",
        action="store_true",
        help="Open an interactive PyVista RGB viewer after saving outputs. Press 's' in the viewer to save screenshots.",
    )
    ap.add_argument("--show_3d_max_points", type=int, default=250000)
    ap.add_argument("--show_3d_point_size", type=float, default=3.0)
    ap.add_argument("--show_3d_background", type=str, default="white")
    ap.add_argument("--show_3d_screenshot_scale", type=int, default=2)

    args = ap.parse_args()

    if args.ply_color_order is not None:
        args.color_order = args.ply_color_order

    out = ensure_dir(args.out_dir)
    layer = load_point_layer(args.input_npz)
    xyz, colors, labels = layer["xyz"], layer["colors"], layer["labels"]
    label_names = layer.get("label_names", DEFAULT_LABEL_NAMES)

    vox = voxelize(xyz, colors, labels, args.voxel_size, args.min_points)

    np.savez_compressed(
        out / "rgb_scene_layer_voxelized.npz",
        xyz=vox["xyz"],
        colors=vox["colors"],
        labels=vox["labels"],
        counts=vox["counts"],
        voxel_indices=vox["voxel_indices"],
        voxel_origin=vox["voxel_origin"],
        voxel_size=args.voxel_size,
        label_names=label_names,
    )

    # Keep the internal NPZ and PNG preview as RGB, but write the final RGB PLY
    # in the requested channel order for compatibility with your downstream viewer.
    rgb_output_colors = convert_color_order(vox["colors"], args.color_order)
    write_ply_xyzrgb(out / "rgb_scene_layer_voxelized_rgb.ply", vox["xyz"], rgb_output_colors)

    # Semantic label PLY is intentionally kept in normal RGB label colors.
    write_ply_xyzrgb(out / "rgb_scene_layer_voxelized_labels.ply", vox["xyz"], label_to_colors(vox["labels"]))

    plot_preview(
        out / "rgb_scene_layer_voxelized_preview.png",
        vox["xyz"],
        vox["colors"],
        vox["labels"],
        "Voxelized RGB Scene Layer",
    )

    stats = {
        "input_points": int(len(xyz)),
        "voxel_points": int(len(vox["xyz"])),
        "voxel_size_m": float(args.voxel_size),
        "min_points_per_voxel": int(args.min_points),
        "reduction_ratio": float(len(vox["xyz"]) / max(len(xyz), 1)),
        "mean_points_per_kept_voxel": float(np.mean(vox["counts"])) if len(vox["counts"]) else 0.0,
        "median_points_per_kept_voxel": float(np.median(vox["counts"])) if len(vox["counts"]) else 0.0,
        "p90_points_per_kept_voxel": float(np.percentile(vox["counts"], 90)) if len(vox["counts"]) else 0.0,
        "rgb_ply_and_show_3d_color_order": str(args.color_order),
    }
    stats.update(label_count_dict(vox["labels"], label_names))
    write_csv_dict(out / "rgb_scene_layer_voxelized_stats.csv", stats)
    write_json(out / "rgb_scene_layer_voxelized_meta.json", stats)

    print(f"Saved voxelized layer to {out}")
    print(f"RGB PLY and show_3d color order: {args.color_order}")
    print(stats)

    if args.show_3d:
        show_3d_rgb_viewer(
            vox["xyz"],
            vox["colors"],
            out,
            color_order=args.color_order,
            max_points=args.show_3d_max_points,
            point_size=args.show_3d_point_size,
            background=args.show_3d_background,
            screenshot_scale=args.show_3d_screenshot_scale,
        )


if __name__ == "__main__":
    main()
