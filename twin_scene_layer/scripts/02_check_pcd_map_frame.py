import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree

from scene3d_common import (
    load_npz_pointcloud,
    map_boundary_points,
    downsample_xyzrgb,
    downsample_points,
    make_transform_matrix_4x4,
    rotate_points_left_90_xy
)


# ============================================================
# Visualization utilities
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


def nearest_distances(source_points, target_points):
    tree = cKDTree(target_points)
    d, _ = tree.query(source_points, k=1)
    return d


def summarize_distances(d):
    d = np.asarray(d)

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
        "max": float(np.max(d)),
    }


def print_metrics(title, metrics):
    print(title)
    print(f"  mean   = {metrics['mean']:.6f} m")
    print(f"  median = {metrics['median']:.6f} m")
    print(f"  p90    = {metrics['p90']:.6f} m")
    print(f"  p95    = {metrics['p95']:.6f} m")
    print(f"  max    = {metrics['max']:.6f} m")


def plot_direct_overlay(
    xyz,
    colors,
    map_points,
    output_path,
    max_scene_points=120000,
    max_map_points=80000,
    rotate_for_paper=True,
):
    xyz_ds, colors_ds = downsample_xyzrgb(
        xyz,
        colors,
        max_points=max_scene_points,
        seed=10
    )

    map_ds = downsample_points(
        map_points,
        max_points=max_map_points,
        seed=11
    )

    scene_xy = xyz_ds[:, :2]
    map_xy = map_ds[:, :2]

    if rotate_for_paper:
        scene_xy = rotate_points_left_90_xy(scene_xy)
        map_xy = rotate_points_left_90_xy(map_xy)

    rgb = colors_ds.astype(np.float64) / 255.0

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        map_xy[:, 0],
        map_xy[:, 1],
        s=0.20,
        c="tab:blue",
        label="reference map boundary",
        alpha=0.65,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        scene_xy[:, 0],
        scene_xy[:, 1],
        s=0.15,
        c=rgb,
        label="VSLAM point cloud",
        alpha=0.60,
        linewidths=0,
        zorder=2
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


def plot_height_projection(
    xyz,
    map_points,
    output_path,
    max_scene_points=120000,
    max_map_points=80000,
    rotate_for_paper=True,
):
    xyz_ds = downsample_points(
        xyz,
        max_points=max_scene_points,
        seed=20
    )

    map_ds = downsample_points(
        map_points,
        max_points=max_map_points,
        seed=21
    )

    scene_xy = xyz_ds[:, :2]
    map_xy = map_ds[:, :2]

    if rotate_for_paper:
        scene_xy = rotate_points_left_90_xy(scene_xy)
        map_xy = rotate_points_left_90_xy(map_xy)

    z = xyz_ds[:, 2]

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        map_xy[:, 0],
        map_xy[:, 1],
        s=0.20,
        c="black",
        label="reference map boundary",
        alpha=0.45,
        linewidths=0,
        zorder=1
    )

    im = ax.scatter(
        scene_xy[:, 0],
        scene_xy[:, 1],
        s=0.15,
        c=z,
        cmap="viridis",
        alpha=0.65,
        linewidths=0,
        zorder=2
    )

    setup_paper_axis(ax)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("raw VSLAM height", rotation=90, labelpad=8)
    cbar.ax.tick_params(labelsize=7.5)

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02
    )

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vslam_npz", default="output/01_inspection/vslam_raw_points.npz")

    parser.add_argument("--real_map", default="data/map/mapnew.pgm")
    parser.add_argument("--real_yaml", default="data/map/mapnew.yaml")

    parser.add_argument("--out_dir", default="output/02_alignment")

    parser.add_argument(
        "--distance_sample",
        type=int,
        default=80000,
        help="Number of PCD points used for rough map-frame consistency metric."
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("============================================================")
    print("02_check_pcd_map_frame.py")
    print("============================================================")
    print("")
    print("Purpose:")
    print("  Check whether merged.pcd is already expressed in the real map frame.")
    print("  If yes, create an identity VSLAM-to-DT transform.")
    print("")

    xyz, colors = load_npz_pointcloud(args.vslam_npz)

    map_points = map_boundary_points(
        args.real_map,
        args.real_yaml,
        threshold=80,
        max_points=120000,
        seed=1
    )

    print("Loaded data:")
    print(f"  VSLAM points     = {len(xyz)}")
    print(f"  map boundary pts = {len(map_points)}")
    print("")

    print("VSLAM x-y range:")
    print(f"  x: {xyz[:, 0].min():.3f} ~ {xyz[:, 0].max():.3f}")
    print(f"  y: {xyz[:, 1].min():.3f} ~ {xyz[:, 1].max():.3f}")
    print(f"  z: {xyz[:, 2].min():.3f} ~ {xyz[:, 2].max():.3f}")
    print("")

    print("Map boundary range:")
    print(f"  x: {map_points[:, 0].min():.3f} ~ {map_points[:, 0].max():.3f}")
    print(f"  y: {map_points[:, 1].min():.3f} ~ {map_points[:, 1].max():.3f}")
    print("")

    # --------------------------------------------------------
    # Rough consistency metric
    # --------------------------------------------------------
    # This metric is not reconstruction accuracy.
    # It is only used to check whether the PCD is roughly in map frame.
    # Many PCD points are not wall points, so the distance can be large.
    # Use it as a diagnostic only.

    xyz_ds, _ = downsample_xyzrgb(
        xyz,
        colors,
        max_points=args.distance_sample,
        seed=30
    )

    map_ds = downsample_points(
        map_points,
        max_points=args.distance_sample,
        seed=31
    )

    d_pcd_to_map = nearest_distances(
        xyz_ds[:, :2],
        map_ds
    )

    metrics = summarize_distances(d_pcd_to_map)

    print("Rough diagnostic distance: PCD x-y -> nearest map boundary")
    print("Note: This is not reconstruction accuracy because many PCD points are not wall points.")
    print_metrics("PCD-to-map-boundary:", metrics)
    print("")

    metrics_df = pd.DataFrame([
        {
            "pcd_to_map_mean": metrics["mean"],
            "pcd_to_map_median": metrics["median"],
            "pcd_to_map_p90": metrics["p90"],
            "pcd_to_map_p95": metrics["p95"],
            "pcd_to_map_max": metrics["max"],
            "vslam_x_min": xyz[:, 0].min(),
            "vslam_x_max": xyz[:, 0].max(),
            "vslam_y_min": xyz[:, 1].min(),
            "vslam_y_max": xyz[:, 1].max(),
            "vslam_z_min": xyz[:, 2].min(),
            "vslam_z_max": xyz[:, 2].max(),
            "map_x_min": map_points[:, 0].min(),
            "map_x_max": map_points[:, 0].max(),
            "map_y_min": map_points[:, 1].min(),
            "map_y_max": map_points[:, 1].max(),
        }
    ])

    metrics_path = os.path.join(args.out_dir, "pcd_map_frame_check_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)

    # --------------------------------------------------------
    # Save identity transform
    # --------------------------------------------------------

    scale = 1.0
    R2 = np.eye(2, dtype=np.float64)
    t2 = np.zeros(2, dtype=np.float64)
    yaw = 0.0

    T4 = make_transform_matrix_4x4(
        scale=scale,
        R2=R2,
        t2=t2,
        floor_z_raw=0.0,
        floor_z_dt=0.0
    )

    tf_path = os.path.join(args.out_dir, "T_DT_from_VSLAM_initial.npz")
    np.savez(
        tf_path,
        scale=scale,
        R2=R2,
        t2=t2,
        yaw=yaw,
        T4_initial_no_z_offset=T4,
        force_scale_1=True,
        source="identity_from_pcd_map_frame_check"
    )

    tf_csv_path = os.path.join(args.out_dir, "T_DT_from_VSLAM_initial.csv")
    pd.DataFrame(T4).to_csv(tf_csv_path, index=False, header=False)

    print(f"Saved identity transform: {tf_path}")
    print(f"Saved identity transform CSV: {tf_csv_path}")
    print(f"Saved metrics: {metrics_path}")

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    overlay_path = os.path.join(args.out_dir, "pcd_direct_map_overlay_rgb.png")

    plot_direct_overlay(
        xyz=xyz,
        colors=colors,
        map_points=map_points,
        output_path=overlay_path
    )

    height_path = os.path.join(args.out_dir, "pcd_direct_map_overlay_height.png")

    plot_height_projection(
        xyz=xyz,
        map_points=map_points,
        output_path=height_path
    )

    print(f"Saved: {overlay_path}")
    print(f"Saved: {height_path}")
    print("")
    print("Next check:")
    print("  Open output/02_alignment/pcd_direct_map_overlay_rgb.png")
    print("")
    print("Decision:")
    print("  If PCD already overlaps the map well, use the generated identity transform")
    print("  and continue to 03_apply_vslam_to_dt_transform.py.")
    print("")
    print("  If PCD does NOT overlap the map, then run the manual")
    print("  02_estimate_vslam_to_dt_transform.py instead.")


if __name__ == "__main__":
    main()