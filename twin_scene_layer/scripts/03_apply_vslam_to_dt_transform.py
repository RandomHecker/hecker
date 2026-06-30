import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scene3d_common import (
    load_npz_pointcloud,
    map_boundary_points,
    downsample_xyzrgb,
    downsample_points,
    apply_similarity_2d_to_xyz,
    make_transform_matrix_4x4,
    save_npz_pointcloud,
    save_ply_xyzrgb,
    rotate_points_left_90_xy
)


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


def plot_aligned_scene_topdown_rgb(
    xyz_dt,
    colors,
    map_points,
    output_path,
    max_points=120000,
    rotate_for_paper=True
):
    xyz_ds, colors_ds = downsample_xyzrgb(
        xyz_dt,
        colors,
        max_points=max_points,
        seed=50
    )

    map_ds = downsample_points(
        map_points,
        max_points=80000,
        seed=51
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
        label="real map boundary",
        alpha=0.65,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        scene_xy[:, 0],
        scene_xy[:, 1],
        s=0.15,
        c=rgb,
        label="aligned VSLAM RGB scene layer",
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


def plot_aligned_scene_topdown_height(
    xyz_dt,
    map_points,
    output_path,
    max_points=120000,
    rotate_for_paper=True
):
    xyz_ds = downsample_points(
        xyz_dt,
        max_points=max_points,
        seed=60
    )

    map_ds = downsample_points(
        map_points,
        max_points=80000,
        seed=61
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
        label="real map boundary",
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
    cbar.set_label("height in DT frame (m)", rotation=90, labelpad=8)
    cbar.ax.tick_params(labelsize=7.5)

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vslam_npz", default="output/01_inspection/vslam_raw_points.npz")
    parser.add_argument("--transform_npz", default="output/02_alignment/T_DT_from_VSLAM_initial.npz")

    parser.add_argument("--real_map", default="data/map/mapnew.pgm")
    parser.add_argument("--real_yaml", default="data/map/mapnew.yaml")

    parser.add_argument("--out_dir", default="output/03_aligned_scene")

    parser.add_argument(
        "--floor_percentile",
        type=float,
        default=2.0,
        help="Raw VSLAM z percentile treated as floor height."
    )

    parser.add_argument(
        "--floor_z_dt",
        type=float,
        default=0.0,
        help="Floor height in digital twin / map frame."
    )

    parser.add_argument(
        "--export_full_ply",
        action="store_true",
        help="Export full aligned point cloud as PLY. It may be large."
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("============================================================")
    print("03_apply_vslam_to_dt_transform.py")
    print("============================================================")
    print("")

    xyz, colors = load_npz_pointcloud(args.vslam_npz)

    tf = np.load(args.transform_npz)

    scale = float(tf["scale"])
    R2 = tf["R2"]
    t2 = tf["t2"]
    yaw = float(tf["yaw"])

    floor_z_raw = np.percentile(xyz[:, 2], args.floor_percentile)

    print("Loaded VSLAM -> DT transform:")
    print(f"  scale = {scale:.9f}")
    print(f"  yaw   = {yaw:.9f} rad = {np.degrees(yaw):.6f} deg")
    print(f"  tx    = {t2[0]:.9f}")
    print(f"  ty    = {t2[1]:.9f}")
    print("")
    print("Vertical alignment:")
    print(f"  raw floor percentile = {args.floor_percentile:.2f}%")
    print(f"  floor_z_raw          = {floor_z_raw:.6f}")
    print(f"  floor_z_dt           = {args.floor_z_dt:.6f}")
    print("")

    xyz_dt = apply_similarity_2d_to_xyz(
        xyz=xyz,
        scale=scale,
        R2=R2,
        t2=t2,
        floor_z_raw=floor_z_raw,
        floor_z_dt=args.floor_z_dt
    )

    T4 = make_transform_matrix_4x4(
        scale=scale,
        R2=R2,
        t2=t2,
        floor_z_raw=floor_z_raw,
        floor_z_dt=args.floor_z_dt
    )

    print("Final 4x4 transform matrix:")
    print(T4)
    print("")

    # --------------------------------------------------------
    # Save transformed scene layer
    # --------------------------------------------------------

    npz_out = os.path.join(args.out_dir, "vslam_aligned_dt_points.npz")
    save_npz_pointcloud(npz_out, xyz_dt, colors)

    tf_final_npz = os.path.join(args.out_dir, "T_DT_from_VSLAM_final.npz")
    np.savez(
        tf_final_npz,
        scale=scale,
        R2=R2,
        t2=t2,
        yaw=yaw,
        floor_z_raw=floor_z_raw,
        floor_z_dt=args.floor_z_dt,
        T4=T4
    )

    tf_csv = os.path.join(args.out_dir, "T_DT_from_VSLAM_final.csv")
    pd.DataFrame(T4).to_csv(tf_csv, index=False, header=False)

    print(f"Saved: {npz_out}")
    print(f"Saved: {tf_final_npz}")
    print(f"Saved: {tf_csv}")

    # --------------------------------------------------------
    # Export PLY
    # --------------------------------------------------------

    xyz_ds, colors_ds = downsample_xyzrgb(
        xyz_dt,
        colors,
        max_points=200000,
        seed=70
    )

    ply_ds = os.path.join(args.out_dir, "vslam_aligned_dt_downsampled.ply")
    save_ply_xyzrgb(ply_ds, xyz_ds, colors_ds)
    print(f"Saved: {ply_ds}")

    if args.export_full_ply:
        ply_full = os.path.join(args.out_dir, "vslam_aligned_dt_full.ply")
        save_ply_xyzrgb(ply_full, xyz_dt, colors)
        print(f"Saved: {ply_full}")

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    map_points = map_boundary_points(
        args.real_map,
        args.real_yaml,
        threshold=80,
        max_points=100000,
        seed=80
    )

    topdown_rgb_path = os.path.join(args.out_dir, "aligned_scene_topdown_rgb.png")

    plot_aligned_scene_topdown_rgb(
        xyz_dt=xyz_dt,
        colors=colors,
        map_points=map_points,
        output_path=topdown_rgb_path
    )

    height_path = os.path.join(args.out_dir, "aligned_scene_topdown_height.png")

    plot_aligned_scene_topdown_height(
        xyz_dt=xyz_dt,
        map_points=map_points,
        output_path=height_path
    )

    print(f"Saved: {topdown_rgb_path}")
    print(f"Saved: {height_path}")

    print("")
    print("Next check:")
    print("  1. Open output/03_aligned_scene/aligned_scene_topdown_rgb.png")
    print("  2. The RGB scene layer should roughly overlap the real map boundary.")
    print("  3. If it is clearly wrong, rerun Step 2 and select better correspondences.")
    print("  4. If it is reasonable, we can continue to geometry-guided filtering.")


if __name__ == "__main__":
    main()