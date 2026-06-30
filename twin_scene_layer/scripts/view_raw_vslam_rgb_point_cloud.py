#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Interactive Raw VSLAM RGB point cloud viewer for thesis figures.

This script visualizes a raw VSLAM RGB point cloud using PyVista.
It provides 3D coordinate axes, bounds, grid labels, and interactive
screenshot saving for selecting a suitable thesis figure viewpoint.

Recommended usage:
    python scripts/view_raw_vslam_rgb_point_cloud.py \
        --pcd data/raw/merged.pcd \
        --out_dir output/raw_vslam_rgb_viewer \
        --color_order bgr

If orange/brown objects appear blue, use:
    --color_order bgr

If the colors are already correct, use:
    --color_order rgb
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pyvista as pv


def load_pcd_with_open3d(pcd_path: Path):
    """Load point cloud from PCD using Open3D."""
    if not pcd_path.exists():
        raise FileNotFoundError(f"PCD file not found: {pcd_path}")

    pcd = o3d.io.read_point_cloud(str(pcd_path))
    xyz = np.asarray(pcd.points, dtype=np.float64)

    if xyz.size == 0:
        raise RuntimeError(f"No points were loaded from: {pcd_path}")

    if pcd.has_colors():
        colors = np.asarray(pcd.colors, dtype=np.float64)
        colors = np.clip(colors, 0.0, 1.0)
    else:
        colors = None

    return xyz, colors


def voxel_downsample_numpy(xyz, colors=None, voxel_size=0.0):
    """
    Simple voxel downsampling using NumPy.

    If voxel_size <= 0, the original point cloud is returned.
    """
    if voxel_size <= 0:
        return xyz, colors

    voxel_index = np.floor(xyz / voxel_size).astype(np.int64)
    _, unique_indices = np.unique(voxel_index, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)

    xyz_ds = xyz[unique_indices]
    colors_ds = colors[unique_indices] if colors is not None else None
    return xyz_ds, colors_ds


def stride_downsample(xyz, colors=None, stride=1):
    """Keep one point every stride points."""
    if stride <= 1:
        return xyz, colors

    xyz_ds = xyz[::stride]
    colors_ds = colors[::stride] if colors is not None else None
    return xyz_ds, colors_ds


def convert_color_order(colors, color_order="bgr"):
    """
    Convert loaded point-cloud colors to RGB order for PyVista rendering.

    Open3D returns colors as Nx3 float values in [0, 1], but depending on how
    the PCD was generated, the stored channels may actually be BGR. If orange
    or brown objects appear blue, use color_order='bgr' to swap R and B.

    Args:
        colors: Nx3 color array in [0, 1].
        color_order:
            'rgb'  - colors are already RGB, no conversion.
            'bgr'  - colors are BGR, convert to RGB.
            'auto' - currently applies the same R/B swap as 'bgr'.

    Returns:
        Nx3 RGB color array in [0, 1].
    """
    if colors is None:
        return None

    colors = np.asarray(colors, dtype=np.float64)
    colors = np.clip(colors, 0.0, 1.0)

    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError(
            f"Expected colors with shape (N, 3), got {colors.shape}"
        )

    if color_order == "rgb":
        return colors

    if color_order == "bgr":
        # BGR -> RGB
        return colors[:, [2, 1, 0]]

    if color_order == "auto":
        # For the symptom orange/brown -> blue, the most likely fix is R/B swap.
        return colors[:, [2, 1, 0]]

    raise ValueError(
        f"Unsupported color_order: {color_order}. "
        "Use one of: rgb, bgr, auto."
    )


def build_pyvista_cloud(xyz, colors=None):
    """Convert point cloud arrays to a PyVista PolyData object."""
    cloud = pv.PolyData(xyz)

    if colors is not None:
        rgb_uint8 = (np.clip(colors, 0.0, 1.0) * 255).astype(np.uint8)
        cloud["RGB"] = rgb_uint8
    else:
        z = xyz[:, 2]
        cloud["height_z"] = z.astype(np.float32)

    return cloud


def save_camera_json(plotter, output_path: Path):
    """Save current camera parameters for reproducible screenshots."""
    camera = plotter.camera

    camera_data = {
        "position": list(camera.position),
        "focal_point": list(camera.focal_point),
        "view_up": list(camera.up),
        "clipping_range": list(camera.clipping_range),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(camera_data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Interactive PyVista viewer for raw VSLAM RGB point cloud."
    )

    parser.add_argument(
        "--pcd",
        type=str,
        required=True,
        help="Path to raw VSLAM PCD file, e.g., data/raw/merged.pcd",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="output/raw_vslam_rgb_viewer",
        help="Output directory for screenshots and camera poses.",
    )
    parser.add_argument(
        "--point_size",
        type=float,
        default=2.0,
        help="Rendered point size.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Keep one point every N points. Use larger value if rendering is slow.",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.0,
        help="Optional voxel downsampling size in meters. 0 disables voxel downsampling.",
    )
    parser.add_argument(
        "--background",
        type=str,
        default="white",
        help="Background color. Recommended: white for thesis figures.",
    )
    parser.add_argument(
        "--window_width",
        type=int,
        default=1600,
        help="Viewer window width.",
    )
    parser.add_argument(
        "--window_height",
        type=int,
        default=1000,
        help="Viewer window height.",
    )
    parser.add_argument(
        "--screenshot_scale",
        type=int,
        default=2,
        help="Magnification factor for saved screenshot.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Raw VSLAM RGB Point Cloud",
        help="Text title shown in the viewer.",
    )
    parser.add_argument(
        "--color_order",
        type=str,
        default="bgr",
        choices=["rgb", "bgr", "auto"],
        help=(
            "Color channel order of the loaded PCD colors before rendering. "
            "Use 'bgr' if orange/brown appears blue. "
            "Use 'rgb' if colors are already correct."
        ),
    )

    args = parser.parse_args()

    pcd_path = Path(args.pcd)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading point cloud: {pcd_path}")
    xyz, colors = load_pcd_with_open3d(pcd_path)

    print(f"[INFO] Loaded points: {len(xyz):,}")
    print(f"[INFO] RGB colors: {'yes' if colors is not None else 'no'}")

    xyz, colors = stride_downsample(xyz, colors, stride=args.stride)
    xyz, colors = voxel_downsample_numpy(xyz, colors, voxel_size=args.voxel_size)

    if colors is not None:
        colors = convert_color_order(colors, color_order=args.color_order)
        print(f"[INFO] Color order correction: {args.color_order} -> RGB for PyVista")

    print(f"[INFO] Display points: {len(xyz):,}")

    cloud = build_pyvista_cloud(xyz, colors)

    plotter = pv.Plotter(
        window_size=(args.window_width, args.window_height),
        title=args.title,
    )

    plotter.set_background(args.background)

    if colors is not None:
        plotter.add_mesh(
            cloud,
            scalars="RGB",
            rgb=True,
            point_size=args.point_size,
            render_points_as_spheres=True,
        )
    else:
        plotter.add_mesh(
            cloud,
            scalars="height_z",
            cmap="viridis",
            point_size=args.point_size,
            render_points_as_spheres=True,
            scalar_bar_args={
                "title": "Height Z (m)",
                "vertical": True,
            },
        )

    bounds = cloud.bounds

    plotter.show_bounds(
        grid="back",
        location="outer",
        all_edges=True,
        ticks="outside",
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
        font_size=12,
        color="black",
        n_xlabels=6,
        n_ylabels=6,
        n_zlabels=5,
    )

    plotter.add_text(
        args.title,
        position="upper_left",
        font_size=16,
        color="black",
    )

    plotter.add_text(
        "Mouse: rotate / pan / zoom | s: save screenshot | q: quit",
        position="lower_left",
        font_size=10,
        color="black",
    )

    screenshot_counter = {"idx": 0}

    def save_screenshot_callback():
        screenshot_counter["idx"] += 1
        idx = screenshot_counter["idx"]

        image_path = out_dir / f"raw_vslam_rgb_view_{idx:03d}.png"
        camera_path = out_dir / f"raw_vslam_rgb_view_{idx:03d}_camera.json"

        plotter.screenshot(
            str(image_path),
            scale=args.screenshot_scale,
            transparent_background=False,
        )
        save_camera_json(plotter, camera_path)

        print(f"[SAVE] Screenshot saved: {image_path}")
        print(f"[SAVE] Camera pose saved: {camera_path}")

    plotter.add_key_event("s", save_screenshot_callback)

    # A reasonable initial camera view.
    plotter.view_isometric()
    plotter.camera.zoom(1.15)

    print("[INFO] Viewer opened.")
    print("[INFO] Press 's' to save the current view.")
    print("[INFO] Press 'q' or close the window to exit.")

    plotter.show()


if __name__ == "__main__":
    main()