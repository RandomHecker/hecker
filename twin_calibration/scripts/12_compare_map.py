import argparse
import os
import cv2
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree


# ============================================================
# Utility
# ============================================================

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(path)

    if len(img.shape) == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img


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


def pixel_to_world(xs, ys, height, resolution, origin):
    """
    Convert image pixel coordinate to ROS map world coordinate.
    """
    origin_x, origin_y, _ = origin

    xw = origin_x + xs * resolution
    yw = origin_y + (height - ys) * resolution

    return np.stack([xw, yw], axis=1)


def boundary_to_world_points(boundary, map_yaml):
    ys, xs = np.where(boundary > 0)

    points = pixel_to_world(
        xs=xs,
        ys=ys,
        height=boundary.shape[0],
        resolution=map_yaml["resolution"],
        origin=map_yaml["origin"],
    )

    return points


def apply_transform(points, R, t):
    return (R @ points.T).T + t


def downsample(points, max_points=60000, seed=0):
    if len(points) <= max_points:
        return points

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), max_points, replace=False)
    return points[idx]


def nearest_distances(source_points, target_points):
    tree = cKDTree(target_points)
    d, _ = tree.query(source_points, k=1)
    return d


def summarize_distances(d):
    d = np.asarray(d)

    p95 = np.percentile(d, 95)
    trimmed = d[d <= p95]

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
        "trimmed_mean_p95": float(np.mean(trimmed)),
        "hausdorff": float(np.max(d)),
    }


def print_metrics(title, metrics):
    print(title)
    print(f"  mean              = {metrics['mean']:.6f} m")
    print(f"  median            = {metrics['median']:.6f} m")
    print(f"  p90               = {metrics['p90']:.6f} m")
    print(f"  p95               = {metrics['p95']:.6f} m")
    print(f"  trimmed_mean_p95  = {metrics['trimmed_mean_p95']:.6f} m")
    print(f"  hausdorff         = {metrics['hausdorff']:.6f} m")


def save_boundary_images(real_boundary, twin_boundary, out_dir):
    cv2.imwrite(os.path.join(out_dir, "12_real_boundary.png"), real_boundary * 255)
    cv2.imwrite(os.path.join(out_dir, "12_twin_boundary.png"), twin_boundary * 255)


# ============================================================
# Paper visualization utilities
# ============================================================

def rotate_points_left_90(points):
    """
    Rotate points 90 degrees counter-clockwise for visualization only.

    Original:
        x, y

    Rotated:
        x' = -y
        y' =  x
    """
    out = np.zeros_like(points)
    out[:, 0] = -points[:, 1]
    out[:, 1] =  points[:, 0]
    return out


def setup_paper_axis(ax):
    """
    Remove title, axis labels, ticks, and grid.
    Keep only the outer frame.
    """
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")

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


def set_equal_axis_with_margin(ax, points_list, margin=1.0):
    valid = [p for p in points_list if len(p) > 0]

    if len(valid) == 0:
        return

    pts = np.vstack(valid)

    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)

    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_aspect("equal", adjustable="box")


def plot_overlay(
    real_points,
    twin_points_real,
    output_path,
    zoom=False,
    margin=2.0
):
    """
    Plot real boundary and transformed final twin boundary.

    The points are rotated left 90 degrees only for paper visualization.
    """
    real_vis = rotate_points_left_90(real_points)
    twin_vis = rotate_points_left_90(twin_points_real)

    fig, ax = plt.subplots(figsize=(8, 10))

    ax.scatter(
        real_vis[:, 0],
        real_vis[:, 1],
        s=0.20,
        c="tab:blue",
        label="real boundary",
        alpha=0.70,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        twin_vis[:, 0],
        twin_vis[:, 1],
        s=0.30,
        c="tab:green",
        label="final twin boundary",
        alpha=0.80,
        linewidths=0,
        zorder=2
    )

    if zoom:
        set_equal_axis_with_margin(
            ax,
            [twin_vis],
            margin=margin
        )
    else:
        set_equal_axis_with_margin(
            ax,
            [real_vis, twin_vis],
            margin=1.0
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


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--real_map", default="data/mapnew.pgm")
    parser.add_argument("--real_yaml", default="data/mapnew.yaml")

    parser.add_argument("--twin_map", default="data/twin_map.png")
    parser.add_argument("--twin_yaml", default="data/twin_map.yaml")

    parser.add_argument(
        "--global_tf",
        default="output/global_transform.npz",
        help="Use the original sim-to-real transform for final validation."
    )

    parser.add_argument("--real_threshold", type=int, default=80)
    parser.add_argument("--twin_threshold", type=int, default=80)

    parser.add_argument("--tag", default="final_twin")

    args = parser.parse_args()

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    print("============================================================")
    print("12_compare_map.py")
    print("============================================================")
    print(f"Real map : {args.real_map}")
    print(f"Twin map : {args.twin_map}")
    print(f"Global tf: {args.global_tf}")
    print("")
    print("Important:")
    print("  For final validation, this script should normally use")
    print("  output/global_transform.npz obtained from the original sim_map registration.")
    print("  Re-registering twin_map with a new transform is useful only as a diagnostic.")
    print("")

    # --------------------------------------------------------
    # Load maps
    # --------------------------------------------------------

    real_img = load_gray(args.real_map)
    twin_img = load_gray(args.twin_map)

    real_yaml = load_yaml(args.real_yaml)
    twin_yaml = load_yaml(args.twin_yaml)

    print("Real image shape:", real_img.shape)
    print("Twin image shape:", twin_img.shape)
    print("Real resolution:", real_yaml["resolution"])
    print("Twin resolution:", twin_yaml["resolution"])
    print("Real origin:", real_yaml["origin"])
    print("Twin origin:", twin_yaml["origin"])
    print("")

    # --------------------------------------------------------
    # Extract occupied masks and boundaries
    # --------------------------------------------------------

    real_occ = get_occupied_mask(real_img, threshold=args.real_threshold)
    twin_occ = get_occupied_mask(twin_img, threshold=args.twin_threshold)

    real_boundary = extract_boundary(real_occ)
    twin_boundary = extract_boundary(twin_occ)

    save_boundary_images(real_boundary, twin_boundary, out_dir)

    # --------------------------------------------------------
    # Convert to world coordinates
    # --------------------------------------------------------

    real_points = boundary_to_world_points(real_boundary, real_yaml)
    twin_points = boundary_to_world_points(twin_boundary, twin_yaml)

    real_points_ds = downsample(real_points, max_points=80000, seed=1)
    twin_points_ds = downsample(twin_points, max_points=80000, seed=2)

    # --------------------------------------------------------
    # Apply sim/twin -> real global transform
    # --------------------------------------------------------

    tf = np.load(args.global_tf)
    R = tf["R"]
    t = tf["t"]

    twin_points_real = apply_transform(twin_points_ds, R, t)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    d_twin_to_real = nearest_distances(twin_points_real, real_points_ds)
    d_real_to_twin = nearest_distances(real_points_ds, twin_points_real)

    twin_to_real_metrics = summarize_distances(d_twin_to_real)
    real_to_twin_metrics = summarize_distances(d_real_to_twin)

    symmetric_mean = 0.5 * (
        twin_to_real_metrics["mean"] +
        real_to_twin_metrics["mean"]
    )

    symmetric_trimmed = 0.5 * (
        twin_to_real_metrics["trimmed_mean_p95"] +
        real_to_twin_metrics["trimmed_mean_p95"]
    )

    symmetric_hausdorff = max(
        twin_to_real_metrics["hausdorff"],
        real_to_twin_metrics["hausdorff"]
    )

    print("Main metric: twin boundary -> real boundary")
    print_metrics("Twin-to-real:", twin_to_real_metrics)

    print("")
    print("Reference metric: real boundary -> twin boundary")
    print("Note: This may be pessimistic if real map has structures not modeled in twin.")
    print_metrics("Real-to-twin:", real_to_twin_metrics)

    print("")
    print("Symmetric reference:")
    print(f"  symmetric_mean          = {symmetric_mean:.6f} m")
    print(f"  symmetric_trimmed_p95   = {symmetric_trimmed:.6f} m")
    print(f"  symmetric_hausdorff     = {symmetric_hausdorff:.6f} m")

    metrics_df = pd.DataFrame([
        {
            "stage": args.tag,
            "global_tf": args.global_tf,

            "twin_to_real_mean": twin_to_real_metrics["mean"],
            "twin_to_real_median": twin_to_real_metrics["median"],
            "twin_to_real_p90": twin_to_real_metrics["p90"],
            "twin_to_real_p95": twin_to_real_metrics["p95"],
            "twin_to_real_trimmed_mean_p95": twin_to_real_metrics["trimmed_mean_p95"],
            "twin_to_real_hausdorff": twin_to_real_metrics["hausdorff"],

            "real_to_twin_mean": real_to_twin_metrics["mean"],
            "real_to_twin_median": real_to_twin_metrics["median"],
            "real_to_twin_p90": real_to_twin_metrics["p90"],
            "real_to_twin_p95": real_to_twin_metrics["p95"],
            "real_to_twin_trimmed_mean_p95": real_to_twin_metrics["trimmed_mean_p95"],
            "real_to_twin_hausdorff": real_to_twin_metrics["hausdorff"],

            "symmetric_mean": symmetric_mean,
            "symmetric_trimmed_p95": symmetric_trimmed,
            "symmetric_hausdorff": symmetric_hausdorff,
        }
    ])

    metrics_path = os.path.join(out_dir, f"12_twin_map_metrics_{args.tag}.csv")
    metrics_df.to_csv(metrics_path, index=False)

    print("")
    print(f"Saved: {metrics_path}")

    # --------------------------------------------------------
    # Visualization: full view
    # --------------------------------------------------------

    full_fig_path = os.path.join(
        out_dir,
        f"12_twin_overlay_full_{args.tag}_paper.png"
    )

    plot_overlay(
        real_points=real_points_ds,
        twin_points_real=twin_points_real,
        output_path=full_fig_path,
        zoom=False,
        margin=1.0
    )

    # --------------------------------------------------------
    # Visualization: zoom based on twin boundary
    # --------------------------------------------------------

    zoom_fig_path = os.path.join(
        out_dir,
        f"12_twin_overlay_zoom_{args.tag}_paper.png"
    )

    plot_overlay(
        real_points=real_points_ds,
        twin_points_real=twin_points_real,
        output_path=zoom_fig_path,
        zoom=True,
        margin=2.0
    )

    print(f"Saved: {full_fig_path}")
    print(f"Saved: {zoom_fig_path}")
    print("")
    print("Please check visually:")
    print("  1. Final twin boundary should overlap the main real boundary.")
    print("  2. Small real-map details not modeled in Isaac Sim may remain unmatched.")
    print("  3. For final validation, use the original global_transform.npz.")
    print("  4. If you also estimate twin_global_transform.npz, use it only as a diagnostic comparison.")


if __name__ == "__main__":
    main()