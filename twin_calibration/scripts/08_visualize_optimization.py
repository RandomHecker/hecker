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

# Chamfer-only:
OPTIMIZED_OBJECTS_CSV = "output/objects_optimized.csv"
OUTPUT_FIG = "output/08_optimization_result_paper.png"
OUTPUT_FIG_ZOOM = "output/08_optimization_result_zoom_paper.png"

# Closure-aware:
# OPTIMIZED_OBJECTS_CSV = "output/objects_optimized_closed.csv"
# OUTPUT_FIG = "output/08_optimization_closed_result_paper.png"
# OUTPUT_FIG_ZOOM = "output/08_optimization_closed_result_zoom_paper.png"

GLOBAL_TF_PATH = "output/global_transform.npz"

BOUNDARY_STEP = 0.05

# For paper figure, labels usually make the figure too crowded.
SHOW_OBJECT_LABELS = False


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


def downsample(points, max_points=30000, seed=0):
    if len(points) <= max_points:
        return points

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), max_points, replace=False)
    return points[idx]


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


def set_equal_axis_with_margin(ax, points_list, margin=1.0):
    valid_points = [p for p in points_list if len(p) > 0]

    if len(valid_points) == 0:
        return

    pts = np.vstack(valid_points)

    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)

    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)
    ax.set_aspect("equal", adjustable="box")


def setup_paper_axis(ax):
    """
    Remove title, axis labels, ticks, and grid.
    Keep only a clean black outer frame.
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


def plot_objects_labels(ax, df, R, t, fontsize=6):
    """
    Optional. Not recommended for paper figures because labels often overlap.
    """
    for _, row in df.iterrows():
        center = np.array([[float(row["x"]), float(row["y"])]])
        center_real = apply_transform(center, R, t)[0]
        center_vis = rotate_points_left_90(center_real.reshape(1, 2))[0]

        ax.text(
            center_vis[0],
            center_vis[1],
            row["name"],
            fontsize=fontsize,
            ha="center",
            va="center",
        )


def plot_alignment(
    real_points_vis,
    initial_pts_vis,
    opt_pts_vis,
    output_path,
    zoom=False,
):
    fig, ax = plt.subplots(figsize=(8, 10))

    ax.scatter(
        real_points_vis[:, 0],
        real_points_vis[:, 1],
        s=0.20,
        c="tab:blue",
        label="real boundary",
        alpha=0.75,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        initial_pts_vis[:, 0],
        initial_pts_vis[:, 1],
        s=0.45,
        c="tab:orange",
        label="initial sim boundary",
        alpha=0.75,
        linewidths=0,
        zorder=2
    )

    ax.scatter(
        opt_pts_vis[:, 0],
        opt_pts_vis[:, 1],
        s=0.45,
        c="tab:green",
        label="optimized sim boundary",
        alpha=0.85,
        linewidths=0,
        zorder=3
    )

    if zoom:
        set_equal_axis_with_margin(
            ax,
            [initial_pts_vis, opt_pts_vis],
            margin=2.0,
        )
    else:
        set_equal_axis_with_margin(
            ax,
            [real_points_vis, initial_pts_vis, opt_pts_vis],
            margin=1.0,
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
    print("============================================================")
    print("08_visualize_optimization.py")
    print("============================================================")

    # --------------------------------------------------------
    # Load real boundary
    # --------------------------------------------------------

    real_points = boundary_to_world_points(
        REAL_BOUNDARY_PATH,
        REAL_YAML_PATH,
    )

    real_points = downsample(
        real_points,
        max_points=40000,
        seed=1
    )

    # --------------------------------------------------------
    # Load objects
    # --------------------------------------------------------

    objects_initial = pd.read_csv(INITIAL_OBJECTS_CSV)
    objects_opt = pd.read_csv(OPTIMIZED_OBJECTS_CSV)

    # --------------------------------------------------------
    # Load global transform
    # --------------------------------------------------------

    tf = np.load(GLOBAL_TF_PATH)
    R = tf["R"]
    t = tf["t"]

    # --------------------------------------------------------
    # Convert Isaac object boundaries to point clouds
    # --------------------------------------------------------

    initial_pts = objects_to_points(
        objects_initial,
        step=BOUNDARY_STEP
    )

    opt_pts = objects_to_points(
        objects_opt,
        step=BOUNDARY_STEP
    )

    # Apply sim -> real global transform
    initial_pts_real = apply_transform(initial_pts, R, t)
    opt_pts_real = apply_transform(opt_pts, R, t)

    # Rotate for paper visualization
    real_points_vis = rotate_points_left_90(real_points)
    initial_pts_vis = rotate_points_left_90(initial_pts_real)
    opt_pts_vis = rotate_points_left_90(opt_pts_real)

    # --------------------------------------------------------
    # Full view
    # --------------------------------------------------------

    plot_alignment(
        real_points_vis=real_points_vis,
        initial_pts_vis=initial_pts_vis,
        opt_pts_vis=opt_pts_vis,
        output_path=OUTPUT_FIG,
        zoom=False,
    )

    print(f"Saved: {OUTPUT_FIG}")

    # --------------------------------------------------------
    # Zoomed view around simulated objects
    # --------------------------------------------------------

    plot_alignment(
        real_points_vis=real_points_vis,
        initial_pts_vis=initial_pts_vis,
        opt_pts_vis=opt_pts_vis,
        output_path=OUTPUT_FIG_ZOOM,
        zoom=True,
    )

    print(f"Saved: {OUTPUT_FIG_ZOOM}")
    print("")
    print("Please check visually:")
    print("  1. Optimized sim boundary should be closer to the real boundary than initial sim boundary.")
    print("  2. Optimized sim boundary should still preserve the original topology.")
    print("  3. If local short-wall regions are imperfect, they may need closure repair or manual post-processing.")


if __name__ == "__main__":
    main()