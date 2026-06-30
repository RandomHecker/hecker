import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scene3d_common import (
    read_pcd_xyzrgb,
    save_npz_pointcloud,
    save_ply_xyzrgb,
    downsample_xyzrgb
)


def print_axis_stats(name, values):
    print(f"{name}:")
    print(f"  min    = {np.min(values):.6f}")
    print(f"  max    = {np.max(values):.6f}")
    print(f"  mean   = {np.mean(values):.6f}")
    print(f"  median = {np.median(values):.6f}")
    print(f"  p01    = {np.percentile(values, 1):.6f}")
    print(f"  p99    = {np.percentile(values, 99):.6f}")


def save_projection_plot(xyz, colors, output_path, axes=("x", "y"), max_points=100000):
    axis_to_idx = {
        "x": 0,
        "y": 1,
        "z": 2
    }

    i = axis_to_idx[axes[0]]
    j = axis_to_idx[axes[1]]

    xyz_ds, colors_ds = downsample_xyzrgb(
        xyz,
        colors,
        max_points=max_points,
        seed=10
    )

    rgb = colors_ds.astype(np.float64) / 255.0

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        xyz_ds[:, i],
        xyz_ds[:, j],
        s=0.2,
        c=rgb,
        linewidths=0
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{axes[0]} [VSLAM frame]")
    ax.set_ylabel(f"{axes[1]} [VSLAM frame]")
    ax.grid(True, linewidth=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pcd", default="data/raw/merged.pcd")
    parser.add_argument("--out_dir", default="output/01_inspection")
    parser.add_argument("--export_ply", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("============================================================")
    print("01_inspect_vslam_pcd.py")
    print("============================================================")
    print(f"Input PCD: {args.pcd}")
    print("")

    xyz, colors, header = read_pcd_xyzrgb(args.pcd)

    print("PCD header:")
    for k, v in header.items():
        if k != "HEADER_BYTES":
            print(f"  {k}: {v}")
    print("")

    print("Loaded point cloud:")
    print(f"  points = {len(xyz)}")
    print(f"  fields = x y z rgb")
    print("")

    print_axis_stats("x", xyz[:, 0])
    print_axis_stats("y", xyz[:, 1])
    print_axis_stats("z", xyz[:, 2])
    print("")

    stats_df = pd.DataFrame([
        {
            "num_points": len(xyz),
            "x_min": np.min(xyz[:, 0]),
            "x_max": np.max(xyz[:, 0]),
            "x_mean": np.mean(xyz[:, 0]),
            "x_median": np.median(xyz[:, 0]),
            "x_p01": np.percentile(xyz[:, 0], 1),
            "x_p99": np.percentile(xyz[:, 0], 99),

            "y_min": np.min(xyz[:, 1]),
            "y_max": np.max(xyz[:, 1]),
            "y_mean": np.mean(xyz[:, 1]),
            "y_median": np.median(xyz[:, 1]),
            "y_p01": np.percentile(xyz[:, 1], 1),
            "y_p99": np.percentile(xyz[:, 1], 99),

            "z_min": np.min(xyz[:, 2]),
            "z_max": np.max(xyz[:, 2]),
            "z_mean": np.mean(xyz[:, 2]),
            "z_median": np.median(xyz[:, 2]),
            "z_p01": np.percentile(xyz[:, 2], 1),
            "z_p99": np.percentile(xyz[:, 2], 99),
        }
    ])

    stats_path = os.path.join(args.out_dir, "01_vslam_raw_stats.csv")
    stats_df.to_csv(stats_path, index=False)

    npz_path = os.path.join(args.out_dir, "vslam_raw_points.npz")
    save_npz_pointcloud(npz_path, xyz, colors)

    xy_path = os.path.join(args.out_dir, "01_vslam_raw_xy.png")
    xz_path = os.path.join(args.out_dir, "01_vslam_raw_xz.png")
    yz_path = os.path.join(args.out_dir, "01_vslam_raw_yz.png")

    save_projection_plot(xyz, colors, xy_path, axes=("x", "y"))
    save_projection_plot(xyz, colors, xz_path, axes=("x", "z"))
    save_projection_plot(xyz, colors, yz_path, axes=("y", "z"))

    print(f"Saved: {stats_path}")
    print(f"Saved: {npz_path}")
    print(f"Saved: {xy_path}")
    print(f"Saved: {xz_path}")
    print(f"Saved: {yz_path}")

    if args.export_ply:
        xyz_ds, colors_ds = downsample_xyzrgb(
            xyz,
            colors,
            max_points=200000,
            seed=20
        )

        ply_path = os.path.join(args.out_dir, "01_vslam_raw_downsampled.ply")
        save_ply_xyzrgb(ply_path, xyz_ds, colors_ds)
        print(f"Saved: {ply_path}")

    print("")
    print("Next check:")
    print("  1. Open output/01_inspection/01_vslam_raw_xy.png")
    print("  2. Confirm whether x-y looks like the top-down layout of the scene.")
    print("  3. If x-y looks correct, continue to 02_estimate_vslam_to_dt_transform.py.")


if __name__ == "__main__":
    main()