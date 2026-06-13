import cv2
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

from common import boundary_to_world_points, load_yaml, world_to_pixel


# ============================================================
# User settings
# ============================================================

REAL_MAP_PATH = "data/mapnew.pgm"
REAL_YAML_PATH = "data/mapnew.yaml"

SIM_MAP_PATH = "data/sim_map.png"
SIM_YAML_PATH = "data/sim_map.yaml"

REAL_BOUNDARY_PATH = "output/real_boundary.png"
SIM_BOUNDARY_PATH = "output/sim_boundary.png"

DIST_FIELD_PATH = "output/real_distance_field_m.npy"

OUTPUT_TF_PATH = "output/global_transform.npz"
OUTPUT_OCC_FIG = "output/05_global_registration_occupancy.png"
OUTPUT_BOUNDARY_FIG = "output/05_global_registration_boundary_debug.png"

OCC_THRESHOLD = 80

# Hough / Manhattan orientation settings
HOUGH_MIN_LINE_LENGTH_PX_REAL = 80
HOUGH_MIN_LINE_LENGTH_PX_SIM = 40
HOUGH_MAX_LINE_GAP_PX = 10
HOUGH_THRESHOLD = 50

# Final refinement settings
USE_MANHATTAN_YAW_PRIOR = True
YAW_PRIOR_SIGMA_DEG = 0.35
YAW_PRIOR_WEIGHT = 0.60
YAW_PRIOR_REPEAT = 800


# ============================================================
# Basic geometry
# ============================================================

def transform_points(points, tx, ty, yaw):
    c = np.cos(yaw)
    s = np.sin(yaw)

    R = np.array([
        [c, -s],
        [s,  c]
    ], dtype=np.float64)

    t = np.array([tx, ty], dtype=np.float64)

    return (R @ points.T).T + t


def rotation_only(points, yaw):
    c = np.cos(yaw)
    s = np.sin(yaw)

    R = np.array([
        [c, -s],
        [s,  c]
    ], dtype=np.float64)

    return (R @ points.T).T


def robust_center(points):
    return np.median(points, axis=0)


def downsample(points, max_points=12000, seed=0):
    if len(points) <= max_points:
        return points

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), max_points, replace=False)

    return points[idx]


def normalize_angle_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def normalize_angle_half_pi(angle):
    """
    Normalize orientation modulo 90 degrees into [-45 deg, 45 deg).
    This is suitable for Manhattan-world maps.
    """
    return (angle + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0


# ============================================================
# Image / map utilities
# ============================================================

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


def pixel_to_world_array(xs, ys, height, resolution, origin):
    origin_x, origin_y, _ = origin

    xw = origin_x + xs * resolution
    yw = origin_y + (height - ys) * resolution

    return np.stack([xw, yw], axis=1)


def occupied_points_from_map(map_path, yaml_path, threshold=80):
    img = load_gray(map_path)
    map_yaml = load_yaml(yaml_path)

    occ = img < threshold

    ys, xs = np.where(occ)

    points = pixel_to_world_array(
        xs=xs,
        ys=ys,
        height=img.shape[0],
        resolution=map_yaml["resolution"],
        origin=map_yaml["origin"]
    )

    return points


# ============================================================
# Manhattan orientation estimation
# ============================================================

def estimate_manhattan_axis_from_boundary(
    boundary_path,
    yaml_path,
    min_line_length_px,
    label="map"
):
    """
    Estimate dominant Manhattan axis from boundary image using Hough lines.

    The returned angle is an orientation modulo 90 degrees.
    """

    img = load_gray(boundary_path)
    map_yaml = load_yaml(yaml_path)

    binary = (img > 0).astype(np.uint8) * 255

    lines = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180.0,
        threshold=HOUGH_THRESHOLD,
        minLineLength=min_line_length_px,
        maxLineGap=HOUGH_MAX_LINE_GAP_PX
    )

    if lines is None:
        print(f"[{label}] HoughLinesP found no lines.")
        return None

    angles = []
    weights = []

    height = img.shape[0]
    resolution = map_yaml["resolution"]
    origin = map_yaml["origin"]

    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = line

        p1 = pixel_to_world_array(
            xs=np.array([x1], dtype=np.float64),
            ys=np.array([y1], dtype=np.float64),
            height=height,
            resolution=resolution,
            origin=origin
        )[0]

        p2 = pixel_to_world_array(
            xs=np.array([x2], dtype=np.float64),
            ys=np.array([y2], dtype=np.float64),
            height=height,
            resolution=resolution,
            origin=origin
        )[0]

        v = p2 - p1
        length = np.linalg.norm(v)

        if length < 0.3:
            continue

        angle = np.arctan2(v[1], v[0])
        angle_mod = normalize_angle_half_pi(angle)

        angles.append(angle_mod)
        weights.append(length)

    if len(angles) == 0:
        print(f"[{label}] No valid Hough line segments after filtering.")
        return None

    angles = np.asarray(angles, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    # Find the dominant orientation bin first
    bins = np.linspace(-np.pi / 4.0, np.pi / 4.0, 181)
    hist, edges = np.histogram(angles, bins=bins, weights=weights)
    peak_idx = int(np.argmax(hist))
    peak_center = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])

    # Use only angles near the dominant bin for robust mean
    window = np.deg2rad(12.0)
    diff = normalize_angle_half_pi(angles - peak_center)
    selected = np.abs(diff) < window

    if np.sum(selected) < 5:
        selected = np.ones_like(angles, dtype=bool)

    a = angles[selected]
    w = weights[selected]

    # Circular mean for orientation modulo 90 degrees.
    # Multiplying by 4 makes angles separated by 90 deg equivalent.
    axis = 0.25 * np.arctan2(
        np.sum(w * np.sin(4.0 * a)),
        np.sum(w * np.cos(4.0 * a))
    )

    axis = normalize_angle_half_pi(axis)

    print(f"[{label}] Manhattan axis estimation:")
    print(f"  number of Hough lines        : {len(lines)}")
    print(f"  valid line segments          : {len(angles)}")
    print(f"  selected dominant segments   : {np.sum(selected)}")
    print(f"  dominant axis rad            : {axis:.9f}")
    print(f"  dominant axis deg            : {np.degrees(axis):.6f}")
    print("")

    return axis


def estimate_yaw_candidates_from_manhattan_axes(real_axis, sim_axis):
    """
    Since the Manhattan axis is modulo 90 degrees, generate yaw candidates
    separated by 90 degrees.
    """

    base_yaw = normalize_angle_pi(real_axis - sim_axis)

    candidates = []

    for k in [-2, -1, 0, 1, 2]:
        yaw = normalize_angle_pi(base_yaw + k * np.pi / 2.0)
        candidates.append(yaw)

    # Remove duplicated candidates
    unique = []
    for yaw in candidates:
        if all(abs(normalize_angle_pi(yaw - u)) > np.deg2rad(1e-3) for u in unique):
            unique.append(yaw)

    print("Yaw candidates from Manhattan axes:")
    for yaw in unique:
        print(f"  yaw = {yaw:.9f} rad = {np.degrees(yaw):.6f} deg")
    print("")

    return unique


# ============================================================
# Distance field sampling
# ============================================================

def sample_distance(points_world, dist_field, map_yaml):
    """
    Bilinear sampling of the real-map distance field.

    Do not use round() here. Rounding makes the objective nearly
    piecewise-constant and reduces the effectiveness of refinement.
    """

    height, width = dist_field.shape

    pix = world_to_pixel(
        points_world,
        height=height,
        resolution=map_yaml["resolution"],
        origin=map_yaml["origin"]
    )

    xs = pix[:, 0]
    ys = pix[:, 1]

    valid = (
        (xs >= 0) & (xs < width - 1) &
        (ys >= 0) & (ys < height - 1)
    )

    d = np.ones(len(points_world), dtype=np.float64) * 5.0

    coords = np.vstack([
        ys[valid],
        xs[valid]
    ])

    d[valid] = map_coordinates(
        dist_field,
        coords,
        order=1,
        mode="nearest"
    )

    return d


def trimmed_mean_distance(points_world, dist_field, real_yaml, clip=2.0, keep_ratio=0.90):
    d = sample_distance(points_world, dist_field, real_yaml)
    d = np.clip(d, 0.0, clip)

    n_keep = max(1, int(len(d) * keep_ratio))
    d_sorted = np.sort(d)

    return float(np.mean(d_sorted[:n_keep]))


def distance_stats(points_world, dist_field, real_yaml, clip=5.0):
    d = sample_distance(points_world, dist_field, real_yaml)
    d = np.clip(d, 0.0, clip)

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
        "max": float(np.max(d)),
    }


# ============================================================
# Pose search
# ============================================================

def evaluate_pose(sim_points, tx, ty, yaw, dist_field, real_yaml):
    pts = transform_points(sim_points, tx, ty, yaw)

    return trimmed_mean_distance(
        pts,
        dist_field,
        real_yaml,
        clip=1.5,
        keep_ratio=0.85
    )


def search_translation_for_yaw(
    sim_points,
    real_points,
    dist_field,
    real_yaml,
    yaw,
    trans_range=6.0,
    trans_step=0.5,
):
    """
    Given yaw, estimate translation by robust-center alignment and local grid search.
    """

    real_center = robust_center(real_points)

    sim_rot = rotation_only(sim_points, yaw)
    sim_center = robust_center(sim_rot)

    base_t = real_center - sim_center

    offsets = np.arange(
        -trans_range,
        trans_range + 1e-9,
        trans_step
    )

    best = {
        "score": np.inf,
        "tx": None,
        "ty": None,
        "yaw": yaw,
    }

    for dx in offsets:
        for dy in offsets:
            tx = base_t[0] + dx
            ty = base_t[1] + dy

            score = evaluate_pose(
                sim_points,
                tx,
                ty,
                yaw,
                dist_field,
                real_yaml
            )

            if score < best["score"]:
                best["score"] = score
                best["tx"] = tx
                best["ty"] = ty

    return best


def manhattan_guided_initial_registration(
    sim_points,
    real_points,
    dist_field,
    real_yaml,
    yaw_candidates,
):
    """
    Use Manhattan yaw candidates and translation search to obtain an initial pose.
    """

    print("============================================================")
    print("Manhattan-guided initial registration")
    print("============================================================")
    print("")

    best_global = {
        "score": np.inf,
        "tx": None,
        "ty": None,
        "yaw": None,
    }

    for yaw in yaw_candidates:
        best = search_translation_for_yaw(
            sim_points=sim_points,
            real_points=real_points,
            dist_field=dist_field,
            real_yaml=real_yaml,
            yaw=yaw,
            trans_range=6.0,
            trans_step=0.5
        )

        print(
            f"candidate yaw {np.degrees(yaw):9.4f} deg | "
            f"tx={best['tx']:9.4f}, ty={best['ty']:9.4f}, "
            f"score={best['score']:.6f}"
        )

        if best["score"] < best_global["score"]:
            best_global = best

    print("")
    print("Best initial pose:")
    print(f"  tx       = {best_global['tx']:.9f}")
    print(f"  ty       = {best_global['ty']:.9f}")
    print(f"  yaw rad  = {best_global['yaw']:.9f}")
    print(f"  yaw deg  = {np.degrees(best_global['yaw']):.6f}")
    print(f"  score    = {best_global['score']:.6f}")
    print("")

    return best_global["tx"], best_global["ty"], best_global["yaw"]


def fine_grid_search_pose(
    sim_points,
    real_points,
    dist_field,
    real_yaml,
    tx_center,
    ty_center,
    yaw_center,
    yaw_range_deg=0.8,
    yaw_step_deg=0.05,
    trans_range=0.30,
    trans_step=0.03,
):
    """
    Small coupled pose grid search.

    This searches yaw and translation together.
    It is more reliable than yaw-only sweep when the remaining error is
    a small rotation around a non-origin pivot.
    """

    print("============================================================")
    print("Coupled fine pose grid search")
    print("============================================================")
    print("")

    yaw_offsets = np.deg2rad(
        np.arange(
            -yaw_range_deg,
            yaw_range_deg + 1e-12,
            yaw_step_deg
        )
    )

    trans_offsets = np.arange(
        -trans_range,
        trans_range + 1e-12,
        trans_step
    )

    best = {
        "score": np.inf,
        "tx": tx_center,
        "ty": ty_center,
        "yaw": yaw_center,
    }

    for dyaw in yaw_offsets:
        yaw = yaw_center + dyaw

        for dx in trans_offsets:
            tx = tx_center + dx

            for dy in trans_offsets:
                ty = ty_center + dy

                score = evaluate_pose(
                    sim_points,
                    tx,
                    ty,
                    yaw,
                    dist_field,
                    real_yaml
                )

                if score < best["score"]:
                    best["score"] = score
                    best["tx"] = tx
                    best["ty"] = ty
                    best["yaw"] = yaw

    print("Best fine-grid pose:")
    print(f"  tx       = {best['tx']:.9f}")
    print(f"  ty       = {best['ty']:.9f}")
    print(f"  yaw rad  = {best['yaw']:.9f}")
    print(f"  yaw deg  = {np.degrees(best['yaw']):.6f}")
    print(f"  score    = {best['score']:.6f}")
    print("")

    print("Fine-grid delta:")
    print(f"  dtx      = {best['tx'] - tx_center:.9f} m")
    print(f"  dty      = {best['ty'] - ty_center:.9f} m")
    print(f"  dyaw deg = {np.degrees(best['yaw'] - yaw_center):.9f} deg")
    print("")

    return best["tx"], best["ty"], best["yaw"]


# ============================================================
# Continuous refinement
# ============================================================

def refine_pose_with_chamfer(
    sim_points,
    dist_field,
    real_yaml,
    tx_init,
    ty_init,
    yaw_init,
    yaw_prior=None,
    tx_bound=1.0,
    ty_bound=1.0,
    yaw_bound_deg=2.0,
):
    print("============================================================")
    print("Continuous Chamfer pose refinement")
    print("============================================================")
    print("")

    initial_params = np.array([tx_init, ty_init, yaw_init], dtype=np.float64)

    lower = np.array([
        tx_init - tx_bound,
        ty_init - ty_bound,
        yaw_init - np.deg2rad(yaw_bound_deg)
    ])

    upper = np.array([
        tx_init + tx_bound,
        ty_init + ty_bound,
        yaw_init + np.deg2rad(yaw_bound_deg)
    ])

    def residual_function(params):
        tx, ty, yaw = params

        sim_transformed = transform_points(
            sim_points,
            tx,
            ty,
            yaw
        )

        d = sample_distance(
            sim_transformed,
            dist_field,
            real_yaml
        )

        d = np.clip(d, 0.0, 1.0)

        residuals = [d]

        # Weak prior to the current initialization
        prior_tx = (tx - tx_init) / 0.60
        prior_ty = (ty - ty_init) / 0.60
        prior_yaw = (yaw - yaw_init) / np.deg2rad(2.0)

        residuals.append(
            0.05 * np.array([prior_tx, prior_ty, prior_yaw])
        )

        # Manhattan yaw prior.
        # Use repeated residuals so that the orientation prior has enough
        # influence compared with thousands of distance residuals.
        if USE_MANHATTAN_YAW_PRIOR and yaw_prior is not None:
            yaw_error = normalize_angle_pi(yaw - yaw_prior)
            yaw_prior_residual = (
                YAW_PRIOR_WEIGHT *
                yaw_error /
                np.deg2rad(YAW_PRIOR_SIGMA_DEG)
            )

            residuals.append(
                np.full(
                    YAW_PRIOR_REPEAT,
                    yaw_prior_residual,
                    dtype=np.float64
                )
            )

        return np.concatenate(residuals)

    before_stats = distance_stats(
        transform_points(sim_points, tx_init, ty_init, yaw_init),
        dist_field,
        real_yaml
    )

    print("Before refinement:")
    print(f"  mean   = {before_stats['mean']:.6f} m")
    print(f"  median = {before_stats['median']:.6f} m")
    print(f"  p90    = {before_stats['p90']:.6f} m")
    print("")

    result = least_squares(
        residual_function,
        initial_params,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.35,
        x_scale="jac",
        diff_step=1e-4,
        verbose=2,
        max_nfev=250
    )

    tx_opt, ty_opt, yaw_opt = result.x

    after_stats = distance_stats(
        transform_points(sim_points, tx_opt, ty_opt, yaw_opt),
        dist_field,
        real_yaml
    )

    print("")
    print("After refinement:")
    print(f"  mean   = {after_stats['mean']:.6f} m")
    print(f"  median = {after_stats['median']:.6f} m")
    print(f"  p90    = {after_stats['p90']:.6f} m")
    print("")

    print("Refinement delta:")
    print(f"  dtx      = {tx_opt - tx_init:.9f} m")
    print(f"  dty      = {ty_opt - ty_init:.9f} m")
    print(f"  dyaw deg = {np.degrees(yaw_opt - yaw_init):.9f} deg")
    print("")

    return tx_opt, ty_opt, yaw_opt


# ============================================================
# Visualization
# ============================================================

def rotate_points_left_90(points):
    out = np.zeros_like(points)
    out[:, 0] = -points[:, 1]
    out[:, 1] =  points[:, 0]

    return out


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

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")


def add_compact_legend(ax):
    legend = ax.legend(
        loc="upper right",
        frameon=True,
        fontsize=8,
        markerscale=3.0,
        borderpad=0.3,
        labelspacing=0.25,
        handletextpad=0.4,
        handlelength=1.0,
        borderaxespad=0.3
    )

    legend.get_frame().set_linewidth(0.6)
    legend.get_frame().set_alpha(0.9)


def plot_occupancy_registration(
    real_occ_points,
    sim_initial_occ_points,
    sim_registered_occ_points,
    output_path
):
    real_vis = rotate_points_left_90(real_occ_points)
    sim_initial_vis = rotate_points_left_90(sim_initial_occ_points)
    sim_registered_vis = rotate_points_left_90(sim_registered_occ_points)

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        real_vis[:, 0],
        real_vis[:, 1],
        s=0.10,
        c="tab:blue",
        label="real",
        alpha=0.45,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        sim_initial_vis[:, 0],
        sim_initial_vis[:, 1],
        s=0.10,
        c="tab:orange",
        label="sim initial",
        alpha=0.70,
        linewidths=0,
        zorder=2
    )

    ax.scatter(
        sim_registered_vis[:, 0],
        sim_registered_vis[:, 1],
        s=0.12,
        c="tab:green",
        label="sim registered",
        alpha=0.80,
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

    plt.show()


def plot_boundary_debug(
    real_boundary_points,
    sim_initial_boundary_points,
    sim_registered_boundary_points,
    output_path
):
    real_vis = rotate_points_left_90(real_boundary_points)
    sim_initial_vis = rotate_points_left_90(sim_initial_boundary_points)
    sim_registered_vis = rotate_points_left_90(sim_registered_boundary_points)

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        real_vis[:, 0],
        real_vis[:, 1],
        s=0.20,
        c="tab:blue",
        label="real",
        alpha=0.80,
        linewidths=0,
        zorder=1
    )

    ax.scatter(
        sim_initial_vis[:, 0],
        sim_initial_vis[:, 1],
        s=0.25,
        c="tab:orange",
        label="sim initial",
        alpha=0.75,
        linewidths=0,
        zorder=2
    )

    ax.scatter(
        sim_registered_vis[:, 0],
        sim_registered_vis[:, 1],
        s=0.25,
        c="tab:green",
        label="sim registered",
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

    plt.show()


# ============================================================
# Main
# ============================================================

def main():
    print("============================================================")
    print("05_global_map_register.py")
    print("Manhattan-guided global registration")
    print("============================================================")
    print("")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    real_yaml = load_yaml(REAL_YAML_PATH)
    dist_field = np.load(DIST_FIELD_PATH)

    real_boundary_points = boundary_to_world_points(
        REAL_BOUNDARY_PATH,
        REAL_YAML_PATH
    )

    sim_boundary_points = boundary_to_world_points(
        SIM_BOUNDARY_PATH,
        SIM_YAML_PATH
    )

    real_boundary_ds = downsample(real_boundary_points, 20000, seed=1)
    sim_boundary_ds = downsample(sim_boundary_points, 15000, seed=2)

    real_boundary_coarse = downsample(real_boundary_points, 6000, seed=3)
    sim_boundary_coarse = downsample(sim_boundary_points, 4000, seed=4)

    real_occ_points = occupied_points_from_map(
        REAL_MAP_PATH,
        REAL_YAML_PATH,
        threshold=OCC_THRESHOLD
    )

    sim_occ_points = occupied_points_from_map(
        SIM_MAP_PATH,
        SIM_YAML_PATH,
        threshold=OCC_THRESHOLD
    )

    real_occ_ds = downsample(real_occ_points, 120000, seed=5)
    sim_occ_ds = downsample(sim_occ_points, 80000, seed=6)

    print("Loaded points:")
    print(f"  real boundary full   : {real_boundary_points.shape}")
    print(f"  sim boundary full    : {sim_boundary_points.shape}")
    print(f"  real occupancy full  : {real_occ_points.shape}")
    print(f"  sim occupancy full   : {sim_occ_points.shape}")
    print("")

    # --------------------------------------------------------
    # Initial distance before registration
    # --------------------------------------------------------

    initial_stats = distance_stats(
        sim_boundary_ds,
        dist_field,
        real_yaml
    )

    print("Initial sim-to-real boundary distance:")
    print(f"  mean   = {initial_stats['mean']:.6f} m")
    print(f"  median = {initial_stats['median']:.6f} m")
    print(f"  p90    = {initial_stats['p90']:.6f} m")
    print("")

    # --------------------------------------------------------
    # Manhattan orientation estimation
    # --------------------------------------------------------

    real_axis = estimate_manhattan_axis_from_boundary(
        REAL_BOUNDARY_PATH,
        REAL_YAML_PATH,
        min_line_length_px=HOUGH_MIN_LINE_LENGTH_PX_REAL,
        label="real"
    )

    sim_axis = estimate_manhattan_axis_from_boundary(
        SIM_BOUNDARY_PATH,
        SIM_YAML_PATH,
        min_line_length_px=HOUGH_MIN_LINE_LENGTH_PX_SIM,
        label="sim"
    )

    if real_axis is not None and sim_axis is not None:
        yaw_candidates = estimate_yaw_candidates_from_manhattan_axes(
            real_axis,
            sim_axis
        )
    else:
        print("Manhattan yaw estimation failed. Falling back to full yaw candidates.")
        yaw_candidates = [
            np.deg2rad(a) for a in np.arange(-180.0, 180.0, 15.0)
        ]

    # --------------------------------------------------------
    # Initial registration from Manhattan yaw candidates
    # --------------------------------------------------------

    tx0, ty0, yaw0 = manhattan_guided_initial_registration(
        sim_points=sim_boundary_coarse,
        real_points=real_boundary_coarse,
        dist_field=dist_field,
        real_yaml=real_yaml,
        yaw_candidates=yaw_candidates
    )

    yaw_prior = yaw0

    # --------------------------------------------------------
    # First continuous refinement
    # --------------------------------------------------------

    tx1, ty1, yaw1 = refine_pose_with_chamfer(
        sim_points=sim_boundary_ds,
        dist_field=dist_field,
        real_yaml=real_yaml,
        tx_init=tx0,
        ty_init=ty0,
        yaw_init=yaw0,
        yaw_prior=yaw_prior,
        tx_bound=1.0,
        ty_bound=1.0,
        yaw_bound_deg=2.0
    )

    # --------------------------------------------------------
    # Coupled fine pose grid search
    # --------------------------------------------------------

    sim_boundary_fine_grid = downsample(
        sim_boundary_points,
        max_points=7000,
        seed=30
    )

    tx2, ty2, yaw2 = fine_grid_search_pose(
        sim_points=sim_boundary_fine_grid,
        real_points=real_boundary_coarse,
        dist_field=dist_field,
        real_yaml=real_yaml,
        tx_center=tx1,
        ty_center=ty1,
        yaw_center=yaw1,
        yaw_range_deg=0.6,
        yaw_step_deg=0.03,
        trans_range=0.20,
        trans_step=0.02
    )

    # --------------------------------------------------------
    # Final continuous refinement with strong yaw prior
    # --------------------------------------------------------

    tx_final, ty_final, yaw_final = refine_pose_with_chamfer(
        sim_points=sim_boundary_ds,
        dist_field=dist_field,
        real_yaml=real_yaml,
        tx_init=tx2,
        ty_init=ty2,
        yaw_init=yaw2,
        yaw_prior=yaw_prior,
        tx_bound=0.30,
        ty_bound=0.30,
        yaw_bound_deg=0.6
    )

    print("============================================================")
    print("Final registered sim -> real transform")
    print("============================================================")
    print(f"  tx       = {tx_final:.9f}")
    print(f"  ty       = {ty_final:.9f}")
    print(f"  yaw rad  = {yaw_final:.9f}")
    print(f"  yaw deg  = {np.degrees(yaw_final):.6f}")
    print("")

    # --------------------------------------------------------
    # Final distance report
    # --------------------------------------------------------

    final_registered_boundary = transform_points(
        sim_boundary_ds,
        tx_final,
        ty_final,
        yaw_final
    )

    final_stats = distance_stats(
        final_registered_boundary,
        dist_field,
        real_yaml
    )

    print("Final registered sim-to-real boundary distance:")
    print(f"  mean   = {final_stats['mean']:.6f} m")
    print(f"  median = {final_stats['median']:.6f} m")
    print(f"  p90    = {final_stats['p90']:.6f} m")
    print(f"  p95    = {final_stats['p95']:.6f} m")
    print("")

    improvement = (
        initial_stats["mean"] - final_stats["mean"]
    ) / initial_stats["mean"] * 100.0

    print(f"Mean distance improvement from initial sim: {improvement:.2f}%")
    print("")

    # --------------------------------------------------------
    # Save transform
    # --------------------------------------------------------

    c = np.cos(yaw_final)
    s = np.sin(yaw_final)

    R = np.array([
        [c, -s],
        [s,  c]
    ], dtype=np.float64)

    t = np.array([tx_final, ty_final], dtype=np.float64)

    np.savez(
        OUTPUT_TF_PATH,
        R=R,
        t=t,
        theta=yaw_final,
        tx=tx_final,
        ty=ty_final
    )

    print(f"Saved: {OUTPUT_TF_PATH}")
    print("")

    # --------------------------------------------------------
    # Visualization using occupancy
    # --------------------------------------------------------

    sim_occ_registered = transform_points(
        sim_occ_ds,
        tx_final,
        ty_final,
        yaw_final
    )

    plot_occupancy_registration(
        real_occ_points=real_occ_ds,
        sim_initial_occ_points=sim_occ_ds,
        sim_registered_occ_points=sim_occ_registered,
        output_path=OUTPUT_OCC_FIG
    )

    print(f"Saved: {OUTPUT_OCC_FIG}")

    # --------------------------------------------------------
    # Boundary debug figure
    # --------------------------------------------------------

    sim_boundary_registered_debug = transform_points(
        sim_boundary_ds,
        tx_final,
        ty_final,
        yaw_final
    )

    plot_boundary_debug(
        real_boundary_points=real_boundary_ds,
        sim_initial_boundary_points=sim_boundary_ds,
        sim_registered_boundary_points=sim_boundary_registered_debug,
        output_path=OUTPUT_BOUNDARY_FIG
    )

    print(f"Saved: {OUTPUT_BOUNDARY_FIG}")


if __name__ == "__main__":
    main()