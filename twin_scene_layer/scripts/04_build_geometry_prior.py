import os
import argparse
import cv2
import yaml
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree

from scene3d_common import (
    load_gray,
    load_yaml,
    pixel_to_world,
    map_boundary_points,
    downsample_points,
    rotate_points_left_90_xy
)


# ============================================================
# Basic utilities
# ============================================================

def get_occupied_mask(img, threshold=80):
    """
    Black / near-black pixels are treated as occupied.
    """
    return (img < threshold).astype(np.uint8)


def extract_boundary(mask):
    """
    Extract obstacle boundary from binary occupied mask.
    """
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)
    boundary = mask - eroded
    return boundary


def mask_to_world_points(mask, map_yaml):
    """
    Convert nonzero pixels in a mask to ROS map world coordinates.
    """
    ys, xs = np.where(mask > 0)

    points = pixel_to_world(
        xs=xs,
        ys=ys,
        height=mask.shape[0],
        resolution=map_yaml["resolution"],
        origin=map_yaml["origin"]
    )

    return points


def apply_transform(points, R, t):
    """
    Apply 2D transform:
        p_real = R @ p_twin + t
    """
    return (R @ points.T).T + t


# ============================================================
# Visualization
# ============================================================

def setup_paper_axis(ax):
    ax.set_aspect("equal", adjustable="box")

    ax.set_xticks([])
    ax.set_yticks([])

    ax.tick_params(
        left=False,
        bottom=False,
        labelleft=False,
        labelbottom=False
    )

    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")


def add_compact_legend(ax):
    legend = ax.legend(
        loc="upper right",
        frameon=True,
        fontsize=7.5,
        markerscale=2.8,
        borderpad=0.22,
        labelspacing=0.22,
        handletextpad=0.32,
        handlelength=0.85,
        borderaxespad=0.22
    )

    legend.get_frame().set_linewidth(0.6)
    legend.get_frame().set_alpha(0.90)


def plot_prior_preview(
    real_points,
    twin_boundary_real,
    twin_occ_real,
    output_path
):
    real_ds = downsample_points(
        real_points,
        max_points=80000,
        seed=1
    )

    boundary_ds = downsample_points(
        twin_boundary_real,
        max_points=80000,
        seed=2
    )

    occ_ds = downsample_points(
        twin_occ_real,
        max_points=120000,
        seed=3
    )

    real_vis = rotate_points_left_90_xy(real_ds)
    boundary_vis = rotate_points_left_90_xy(boundary_ds)
    occ_vis = rotate_points_left_90_xy(occ_ds)

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        real_vis[:, 0],
        real_vis[:, 1],
        s=0.20,
        c="tab:blue",
        label="real map boundary",
        alpha=0.55,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        occ_vis[:, 0],
        occ_vis[:, 1],
        s=0.12,
        c="tab:gray",
        label="final twin occupancy",
        alpha=0.35,
        linewidths=0,
        zorder=2
    )

    ax.scatter(
        boundary_vis[:, 0],
        boundary_vis[:, 1],
        s=0.25,
        c="tab:green",
        label="twin geometry prior",
        alpha=0.85,
        linewidths=0,
        zorder=3
    )

    setup_paper_axis(ax)
    add_compact_legend(ax)

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02
    )

    plt.close(fig)


def plot_distance_to_real_check(
    real_points,
    twin_boundary_real,
    output_path
):
    """
    Diagnostic: distance from twin prior boundary to real map boundary.
    This is only used to verify that the prior is in the correct frame.
    """
    real_ds = downsample_points(
        real_points,
        max_points=100000,
        seed=10
    )

    twin_ds = downsample_points(
        twin_boundary_real,
        max_points=100000,
        seed=11
    )

    tree = cKDTree(real_ds)
    d, _ = tree.query(twin_ds, k=1)

    print("Twin-prior boundary -> real-map boundary diagnostic:")
    print(f"  mean   = {np.mean(d):.6f} m")
    print(f"  median = {np.median(d):.6f} m")
    print(f"  p90    = {np.percentile(d, 90):.6f} m")
    print(f"  p95    = {np.percentile(d, 95):.6f} m")
    print("")

    twin_vis = rotate_points_left_90_xy(twin_ds)

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.scatter(
        twin_vis[:, 0],
        twin_vis[:, 1],
        s=0.25,
        c=d,
        cmap="jet",
        alpha=0.85,
        linewidths=0
    )

    setup_paper_axis(ax)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("distance to real boundary (m)", rotation=90, labelpad=8)
    cbar.ax.tick_params(labelsize=7.5)

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02
    )

    plt.close(fig)

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--twin_map",
        default="data/twin/twin_map.png"
    )

    parser.add_argument(
        "--twin_yaml",
        default="data/twin/twin_map.yaml"
    )

    parser.add_argument(
        "--global_tf",
        default="data/calibration/global_transform.npz"
    )

    parser.add_argument(
        "--real_map",
        default="data/map/mapnew.pgm"
    )

    parser.add_argument(
        "--real_yaml",
        default="data/map/mapnew.yaml"
    )

    parser.add_argument(
        "--out_dir",
        default="output/04_geometry_filter"
    )

    parser.add_argument(
        "--twin_threshold",
        type=int,
        default=80
    )

    parser.add_argument(
        "--real_threshold",
        type=int,
        default=80
    )

    parser.add_argument(
        "--boundary_dilate_iter",
        type=int,
        default=0,
        help="Optional dilation of twin boundary prior. Usually keep 0."
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("============================================================")
    print("04_build_twin_map_geometry_prior.py")
    print("============================================================")
    print("")
    print("Geometry prior source:")
    print("  final twin_map occupancy, not object CSV.")
    print("")

    # --------------------------------------------------------
    # Load twin map
    # --------------------------------------------------------

    twin_img = load_gray(args.twin_map)
    twin_yaml = load_yaml(args.twin_yaml)

    twin_occ_mask = get_occupied_mask(
        twin_img,
        threshold=args.twin_threshold
    )

    twin_boundary_mask = extract_boundary(twin_occ_mask)

    if args.boundary_dilate_iter > 0:
        kernel = np.ones((3, 3), np.uint8)
        twin_boundary_mask = cv2.dilate(
            twin_boundary_mask,
            kernel,
            iterations=args.boundary_dilate_iter
        )

    twin_occ_points = mask_to_world_points(
        twin_occ_mask,
        twin_yaml
    )

    twin_boundary_points = mask_to_world_points(
        twin_boundary_mask,
        twin_yaml
    )

    print("Twin map:")
    print(f"  image shape          = {twin_img.shape}")
    print(f"  occupied points      = {len(twin_occ_points)}")
    print(f"  boundary points      = {len(twin_boundary_points)}")
    print(f"  resolution           = {twin_yaml['resolution']}")
    print(f"  origin               = {twin_yaml['origin']}")
    print("")

    # --------------------------------------------------------
    # Apply 3.1 global transform: twin map frame -> real/map frame
    # --------------------------------------------------------

    tf = np.load(args.global_tf)
    R = tf["R"]
    t = tf["t"]

    twin_occ_real = apply_transform(
        twin_occ_points,
        R,
        t
    )

    twin_boundary_real = apply_transform(
        twin_boundary_points,
        R,
        t
    )

    bbox_min = twin_occ_real.min(axis=0)
    bbox_max = twin_occ_real.max(axis=0)

    print("Transformed twin geometry prior in real/map frame:")
    print(f"  bbox x = {bbox_min[0]:.3f} ~ {bbox_max[0]:.3f}")
    print(f"  bbox y = {bbox_min[1]:.3f} ~ {bbox_max[1]:.3f}")
    print("")

    # --------------------------------------------------------
    # Real map points for preview / diagnostic
    # --------------------------------------------------------

    real_points = map_boundary_points(
        args.real_map,
        args.real_yaml,
        threshold=args.real_threshold,
        max_points=120000,
        seed=4
    )

    # --------------------------------------------------------
    # Save prior
    # --------------------------------------------------------

    prior_path = os.path.join(args.out_dir, "static_geometry_prior.npz")

    np.savez_compressed(
        prior_path,
        prior_type="twin_map_boundary",
        twin_occ_points=twin_occ_real,
        twin_boundary_points=twin_boundary_real,
        sample_points=twin_boundary_real,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        source_twin_map=args.twin_map,
        source_twin_yaml=args.twin_yaml,
        source_global_tf=args.global_tf,
    )

    print(f"Saved: {prior_path}")

    # --------------------------------------------------------
    # Save boundary mask images for debugging
    # --------------------------------------------------------

    occ_mask_path = os.path.join(args.out_dir, "twin_occ_mask.png")
    boundary_mask_path = os.path.join(args.out_dir, "twin_boundary_mask.png")

    cv2.imwrite(occ_mask_path, twin_occ_mask * 255)
    cv2.imwrite(boundary_mask_path, twin_boundary_mask * 255)

    print(f"Saved: {occ_mask_path}")
    print(f"Saved: {boundary_mask_path}")

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    preview_path = os.path.join(args.out_dir, "static_geometry_prior_preview.png")

    plot_prior_preview(
        real_points=real_points,
        twin_boundary_real=twin_boundary_real,
        twin_occ_real=twin_occ_real,
        output_path=preview_path
    )

    print(f"Saved: {preview_path}")

    dist_check_path = os.path.join(args.out_dir, "static_geometry_prior_distance_to_real.png")

    diag = plot_distance_to_real_check(
        real_points=real_points,
        twin_boundary_real=twin_boundary_real,
        output_path=dist_check_path
    )

    print(f"Saved: {dist_check_path}")

    diag_path = os.path.join(args.out_dir, "static_geometry_prior_diagnostic.csv")
    import pandas as pd
    pd.DataFrame([diag]).to_csv(diag_path, index=False)

    print(f"Saved: {diag_path}")
    print("")
    print("Next:")
    print("  Open static_geometry_prior_preview.png.")
    print("  It should show the final twin_map geometry, including your manual detail edits.")
    print("")
    print("  If it is aligned with real map, continue to 05_geometry_guided_filter.py.")


if __name__ == "__main__":
    main()