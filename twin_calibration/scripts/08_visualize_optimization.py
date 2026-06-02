import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import boundary_to_world_points
from geometry_model import rectangle_boundary_points, apply_transform


# ============================================================
# Configuration
# ============================================================

REAL_BOUNDARY_PATH = "output/real_boundary.png"
REAL_YAML_PATH = "data/mapnew.yaml"

INITIAL_OBJECTS_CSV = "data/objects_initial.csv"
OPTIMIZED_OBJECTS_CSV = "output/objects_optimized_closed.csv"
GLOBAL_TF_PATH = "output/global_transform.npz"

OUTPUT_FIG = "output/08_optimization_closed_result.png"
OUTPUT_FIG_ZOOM = "output/08_optimization_closed_result_zoom.png"

BOUNDARY_STEP = 0.05


# ============================================================
# Utility
# ============================================================

def objects_to_points(df, step=0.05):
    all_points = []

    for _, row in df.iterrows():
        pts = rectangle_boundary_points(
            x=float(row["x"]),
            y=float(row["y"]),
            length=float(row["scale_x"]),
            width=float(row["scale_y"]),
            theta_deg=float(row["rot_z"]),
            step=step,
        )
        all_points.append(pts)

    if len(all_points) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    return np.vstack(all_points)


def objects_to_points_by_object(df, step=0.05):
    out = {}

    for _, row in df.iterrows():
        pts = rectangle_boundary_points(
            x=float(row["x"]),
            y=float(row["y"]),
            length=float(row["scale_x"]),
            width=float(row["scale_y"]),
            theta_deg=float(row["rot_z"]),
            step=step,
        )
        out[row["name"]] = pts

    return out


def downsample(points, max_points=30000):
    if len(points) <= max_points:
        return points

    idx = np.random.choice(len(points), max_points, replace=False)
    return points[idx]


def set_equal_axis_with_margin(ax, points_list, margin=1.0):
    pts = np.vstack([p for p in points_list if len(p) > 0])

    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)

    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_aspect("equal", adjustable="box")


def plot_objects_labels(ax, df, R, t, fontsize=7):
    for _, row in df.iterrows():
        center = np.array([[float(row["x"]), float(row["y"])]])
        center_real = apply_transform(center, R, t)[0]

        ax.text(
            center_real[0],
            center_real[1],
            row["name"],
            fontsize=fontsize,
            ha="center",
            va="center",
        )


# ============================================================
# Main
# ============================================================

def main():
    print("============================================================")
    print("08_visualize_optimization.py")
    print("============================================================")

    real_points = boundary_to_world_points(
        REAL_BOUNDARY_PATH,
        REAL_YAML_PATH,
    )
    real_points = downsample(real_points, max_points=40000)

    objects_initial = pd.read_csv(INITIAL_OBJECTS_CSV)
    objects_opt = pd.read_csv(OPTIMIZED_OBJECTS_CSV)

    tf = np.load(GLOBAL_TF_PATH)
    R = tf["R"]
    t = tf["t"]

    initial_pts = objects_to_points(objects_initial, step=BOUNDARY_STEP)
    opt_pts = objects_to_points(objects_opt, step=BOUNDARY_STEP)

    initial_pts_real = apply_transform(initial_pts, R, t)
    opt_pts_real = apply_transform(opt_pts, R, t)

    # --------------------------------------------------------
    # Full view
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(
        real_points[:, 0],
        real_points[:, 1],
        s=0.2,
        label="real boundary",
        alpha=0.8,
    )

    ax.scatter(
        initial_pts_real[:, 0],
        initial_pts_real[:, 1],
        s=0.7,
        label="initial Isaac objects",
        alpha=0.8,
    )

    ax.scatter(
        opt_pts_real[:, 0],
        opt_pts_real[:, 1],
        s=0.7,
        label="optimized Isaac objects",
        alpha=0.8,
    )

    plot_objects_labels(ax, objects_opt, R, t, fontsize=6)

    set_equal_axis_with_margin(
        ax,
        [real_points, initial_pts_real, opt_pts_real],
        margin=1.0,
    )

    ax.legend()
    ax.set_title("Initial vs Optimized Isaac Object Alignment")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, linewidth=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=300)
    plt.close(fig)

    print(f"Saved: {OUTPUT_FIG}")

    # --------------------------------------------------------
    # Zoomed view around optimized simulated objects
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(
        real_points[:, 0],
        real_points[:, 1],
        s=0.2,
        label="real boundary",
        alpha=0.7,
    )

    ax.scatter(
        initial_pts_real[:, 0],
        initial_pts_real[:, 1],
        s=0.8,
        label="initial Isaac objects",
        alpha=0.8,
    )

    ax.scatter(
        opt_pts_real[:, 0],
        opt_pts_real[:, 1],
        s=0.8,
        label="optimized Isaac objects",
        alpha=0.8,
    )

    plot_objects_labels(ax, objects_opt, R, t, fontsize=6)

    # Zoom based on simulated objects only
    set_equal_axis_with_margin(
        ax,
        [initial_pts_real, opt_pts_real],
        margin=2.0,
    )

    ax.legend()
    ax.set_title("Zoomed View: Object-Level Geometry Optimization")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, linewidth=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG_ZOOM, dpi=300)
    plt.close(fig)

    print(f"Saved: {OUTPUT_FIG_ZOOM}")
    print("")
    print("Please check visually:")
    print("  1. Optimized objects should be closer to the real boundary than initial objects.")
    print("  2. Optimized objects should still preserve the original topology.")
    print("  3. If some labels overlap, that is only a visualization issue.")


if __name__ == "__main__":
    main()