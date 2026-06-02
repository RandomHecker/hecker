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
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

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


def downsample(points, max_points=60000):
    if len(points) <= max_points:
        return points

    idx = np.random.choice(len(points), max_points, replace=False)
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
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--real_map", default="data/mapnew.pgm")
    parser.add_argument("--real_yaml", default="data/mapnew.yaml")

    parser.add_argument("--twin_map", default="data/twin_map.png")
    parser.add_argument("--twin_yaml", default="data/twin_map.yaml")

    parser.add_argument("--global_tf", default="output/global_transform.npz")

    parser.add_argument("--real_threshold", type=int, default=80)
    parser.add_argument("--twin_threshold", type=int, default=80)

    parser.add_argument("--tag", default="twin_final")

    args = parser.parse_args()

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    print("============================================================")
    print("12_compare_twin_map.py")
    print("============================================================")
    print(f"Real map : {args.real_map}")
    print(f"Twin map : {args.twin_map}")
    print(f"Global tf: {args.global_tf}")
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

    real_points_ds = downsample(real_points, max_points=80000)
    twin_points_ds = downsample(twin_points, max_points=80000)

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

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(
        real_points_ds[:, 0],
        real_points_ds[:, 1],
        s=0.2,
        label="real boundary",
        alpha=0.7,
    )

    ax.scatter(
        twin_points_real[:, 0],
        twin_points_real[:, 1],
        s=0.3,
        label="twin boundary transformed to real frame",
        alpha=0.7,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3)
    ax.legend()
    ax.set_title("Real Map vs Final Twin Map Boundary")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    full_fig_path = os.path.join(out_dir, f"12_twin_overlay_full_{args.tag}.png")
    plt.tight_layout()
    plt.savefig(full_fig_path, dpi=300)
    plt.close(fig)

    # --------------------------------------------------------
    # Visualization: zoom based on twin boundary
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(
        real_points_ds[:, 0],
        real_points_ds[:, 1],
        s=0.2,
        label="real boundary",
        alpha=0.7,
    )

    ax.scatter(
        twin_points_real[:, 0],
        twin_points_real[:, 1],
        s=0.3,
        label="final twin boundary",
        alpha=0.7,
    )

    xmin, ymin = twin_points_real.min(axis=0)
    xmax, ymax = twin_points_real.max(axis=0)

    margin = 2.0
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3)
    ax.legend()
    ax.set_title("Zoomed Overlay: Real Map vs Final Twin Map")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    zoom_fig_path = os.path.join(out_dir, f"12_twin_overlay_zoom_{args.tag}.png")
    plt.tight_layout()
    plt.savefig(zoom_fig_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {full_fig_path}")
    print(f"Saved: {zoom_fig_path}")
    print("")
    print("Please check visually:")
    print("  1. Twin boundary should overlap the main real boundary.")
    print("  2. Small real-map details not modeled in Isaac Sim may remain unmatched.")
    print("  3. If the whole twin map is shifted or rotated, check twin_map.yaml origin and global_transform.npz.")
    print("  4. If only local gaps exist, manually adjust or repair local short walls.")


if __name__ == "__main__":
    main()