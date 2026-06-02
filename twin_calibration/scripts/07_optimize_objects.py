import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

from common import load_yaml, world_to_pixel
from geometry_model import apply_transform


# ============================================================
# Configuration
# ============================================================

OBJECTS_CSV = "data/objects_initial.csv"
REAL_YAML_PATH = "data/mapnew.yaml"
DIST_FIELD_PATH = "output/real_distance_field_m.npy"
GLOBAL_TF_PATH = "output/global_transform.npz"

OUTPUT_OBJECTS_CSV = "output/objects_optimized.csv"
OUTPUT_DELTA_CSV = "output/objects_optimization_delta.csv"


# ------------------------------------------------------------
# Optimization range
# ------------------------------------------------------------

WALL_XY_BOUND = 0.75
WALL_LENGTH_BOUND = 2.5

COLUMN_XY_BOUND = 0.5
COLUMN_SIZE_BOUND = 0.5

MIN_WALL_LENGTH = 0.20
MIN_COLUMN_SIZE = 0.20

BOUNDARY_STEP = 0.05

MAX_DISTANCE_CLIP = 1.00

W_CHAMFER = 1.0
W_PRIOR_WALL_XY = 0.08
W_PRIOR_WALL_LENGTH = 0.05
W_PRIOR_COLUMN_XY = 0.10
W_PRIOR_COLUMN_SIZE = 0.08

MAX_NFEV = 250


# ============================================================
# Fixed-count rectangle sampling
# ============================================================

def build_sampling_configs(df, step=0.05):
    """
    Precompute fixed sampling counts for each object.

    Important:
    scipy.optimize.least_squares requires the residual vector length
    to stay constant. Therefore, the number of boundary points for each
    object must not change during optimization.
    """
    configs = {}

    for _, row in df.iterrows():
        length = float(row["scale_x"])
        width = float(row["scale_y"])

        n_length = max(2, int(np.ceil(length / step)))
        n_width = max(2, int(np.ceil(width / step)))

        configs[row["name"]] = {
            "n_length": n_length,
            "n_width": n_width,
        }

    return configs


def rectangle_boundary_points_fixed_count(
    x,
    y,
    length,
    width,
    theta_deg,
    n_length,
    n_width,
):
    """
    Generate boundary points of a rotated rectangle with fixed point count.

    The number of samples does not depend on the current length/width.
    This avoids changing residual size during least_squares optimization.
    """

    length = float(length)
    width = float(width)

    if length <= 0 or width <= 0:
        raise ValueError(f"Invalid rectangle size: length={length}, width={width}")

    half_l = length / 2.0
    half_w = width / 2.0

    # Four corners in local coordinate
    p00 = np.array([-half_l, -half_w])
    p10 = np.array([ half_l, -half_w])
    p11 = np.array([ half_l,  half_w])
    p01 = np.array([-half_l,  half_w])

    points = []

    # bottom edge: length direction
    for a in np.linspace(0.0, 1.0, n_length, endpoint=True):
        points.append((1.0 - a) * p00 + a * p10)

    # right edge: width direction
    for a in np.linspace(0.0, 1.0, n_width, endpoint=True):
        points.append((1.0 - a) * p10 + a * p11)

    # top edge: length direction
    for a in np.linspace(0.0, 1.0, n_length, endpoint=True):
        points.append((1.0 - a) * p11 + a * p01)

    # left edge: width direction
    for a in np.linspace(0.0, 1.0, n_width, endpoint=True):
        points.append((1.0 - a) * p01 + a * p00)

    points = np.array(points, dtype=np.float64)

    theta = np.deg2rad(theta_deg)
    c = np.cos(theta)
    s = np.sin(theta)

    R = np.array([
        [c, -s],
        [s,  c],
    ], dtype=np.float64)

    t = np.array([x, y], dtype=np.float64)

    return (R @ points.T).T + t


# ============================================================
# Basic utilities
# ============================================================

def load_inputs():
    objects = pd.read_csv(OBJECTS_CSV)
    real_yaml = load_yaml(REAL_YAML_PATH)
    dist_field = np.load(DIST_FIELD_PATH)

    global_tf = np.load(GLOBAL_TF_PATH)
    R_global = global_tf["R"]
    t_global = global_tf["t"]

    return objects, real_yaml, dist_field, R_global, t_global


def pack_params(df):
    """
    wall:
        x, y, scale_x

    column:
        x, y, scale_x, scale_y
    """
    params = []

    for _, row in df.iterrows():
        if row["type"] == "wall":
            params.extend([
                float(row["x"]),
                float(row["y"]),
                float(row["scale_x"]),
            ])

        elif row["type"] == "column":
            params.extend([
                float(row["x"]),
                float(row["y"]),
                float(row["scale_x"]),
                float(row["scale_y"]),
            ])

        else:
            raise ValueError(f"Unknown object type: {row['type']}")

    return np.array(params, dtype=np.float64)


def unpack_params(params, df_template):
    df = df_template.copy()
    idx = 0

    for i, row in df.iterrows():
        if row["type"] == "wall":
            df.at[i, "x"] = params[idx]
            df.at[i, "y"] = params[idx + 1]
            df.at[i, "scale_x"] = params[idx + 2]
            idx += 3

        elif row["type"] == "column":
            df.at[i, "x"] = params[idx]
            df.at[i, "y"] = params[idx + 1]
            df.at[i, "scale_x"] = params[idx + 2]
            df.at[i, "scale_y"] = params[idx + 3]
            idx += 4

    return df


def objects_to_boundary_points(df, sampling_configs):
    all_points = []

    for _, row in df.iterrows():
        name = row["name"]
        config = sampling_configs[name]

        pts = rectangle_boundary_points_fixed_count(
            x=float(row["x"]),
            y=float(row["y"]),
            length=float(row["scale_x"]),
            width=float(row["scale_y"]),
            theta_deg=float(row["rot_z"]),
            n_length=config["n_length"],
            n_width=config["n_width"],
        )

        all_points.append(pts)

    if len(all_points) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    return np.vstack(all_points)


def sample_distance(points_world, dist_field, real_yaml):
    """
    Sample the real-map distance field using bilinear interpolation.

    This is important for optimization.
    If we use round() to access pixels, the residual becomes piecewise constant,
    and scipy least_squares may stop immediately because the numerical gradient is zero.
    """
    height, width = dist_field.shape
    resolution = real_yaml["resolution"]
    origin = real_yaml["origin"]

    pix = world_to_pixel(
        points_world,
        height=height,
        resolution=resolution,
        origin=origin,
    )

    xs = pix[:, 0]
    ys = pix[:, 1]

    valid = (
        (xs >= 0) & (xs <= width - 1) &
        (ys >= 0) & (ys <= height - 1)
    )

    d = np.ones(len(points_world), dtype=np.float64) * MAX_DISTANCE_CLIP

    if np.any(valid):
        coords = np.vstack([
            ys[valid],
            xs[valid],
        ])

        d_valid = map_coordinates(
            dist_field,
            coords,
            order=1,          # bilinear interpolation
            mode="nearest",
        )

        d[valid] = d_valid

    d = np.clip(d, 0.0, MAX_DISTANCE_CLIP)

    return d


def build_bounds(objects):
    lower = []
    upper = []

    for _, row in objects.iterrows():
        if row["type"] == "wall":
            x0 = float(row["x"])
            y0 = float(row["y"])
            l0 = float(row["scale_x"])

            lower.extend([
                x0 - WALL_XY_BOUND,
                y0 - WALL_XY_BOUND,
                max(MIN_WALL_LENGTH, l0 - WALL_LENGTH_BOUND),
            ])

            upper.extend([
                x0 + WALL_XY_BOUND,
                y0 + WALL_XY_BOUND,
                l0 + WALL_LENGTH_BOUND,
            ])

        elif row["type"] == "column":
            x0 = float(row["x"])
            y0 = float(row["y"])
            sx0 = float(row["scale_x"])
            sy0 = float(row["scale_y"])

            lower.extend([
                x0 - COLUMN_XY_BOUND,
                y0 - COLUMN_XY_BOUND,
                max(MIN_COLUMN_SIZE, sx0 - COLUMN_SIZE_BOUND),
                max(MIN_COLUMN_SIZE, sy0 - COLUMN_SIZE_BOUND),
            ])

            upper.extend([
                x0 + COLUMN_XY_BOUND,
                y0 + COLUMN_XY_BOUND,
                sx0 + COLUMN_SIZE_BOUND,
                sy0 + COLUMN_SIZE_BOUND,
            ])

    return np.array(lower, dtype=np.float64), np.array(upper, dtype=np.float64)


def prior_residuals(params, initial_params, objects):
    residuals = []
    idx = 0

    for _, row in objects.iterrows():
        if row["type"] == "wall":
            dx = params[idx] - initial_params[idx]
            dy = params[idx + 1] - initial_params[idx + 1]
            dl = params[idx + 2] - initial_params[idx + 2]

            residuals.extend([
                W_PRIOR_WALL_XY * dx,
                W_PRIOR_WALL_XY * dy,
                W_PRIOR_WALL_LENGTH * dl,
            ])

            idx += 3

        elif row["type"] == "column":
            dx = params[idx] - initial_params[idx]
            dy = params[idx + 1] - initial_params[idx + 1]
            dsx = params[idx + 2] - initial_params[idx + 2]
            dsy = params[idx + 3] - initial_params[idx + 3]

            residuals.extend([
                W_PRIOR_COLUMN_XY * dx,
                W_PRIOR_COLUMN_XY * dy,
                W_PRIOR_COLUMN_SIZE * dsx,
                W_PRIOR_COLUMN_SIZE * dsy,
            ])

            idx += 4

    return np.array(residuals, dtype=np.float64)


def compute_mean_object_distance(
    df,
    sampling_configs,
    R_global,
    t_global,
    dist_field,
    real_yaml,
):
    sim_pts = objects_to_boundary_points(df, sampling_configs)
    sim_pts_real_frame = apply_transform(sim_pts, R_global, t_global)

    d = sample_distance(sim_pts_real_frame, dist_field, real_yaml)

    return float(np.mean(d)), float(np.median(d)), float(np.percentile(d, 90))


def make_delta_table(initial_df, optimized_df):
    rows = []

    for i in range(len(initial_df)):
        a = initial_df.iloc[i]
        b = optimized_df.iloc[i]

        if a["type"] == "wall":
            xy_bound = WALL_XY_BOUND
            sx_bound = WALL_LENGTH_BOUND
            sy_bound = None
        else:
            xy_bound = COLUMN_XY_BOUND
            sx_bound = COLUMN_SIZE_BOUND
            sy_bound = COLUMN_SIZE_BOUND

        dx = b["x"] - a["x"]
        dy = b["y"] - a["y"]
        dsx = b["scale_x"] - a["scale_x"]
        dsy = b["scale_y"] - a["scale_y"]

        row = {
            "name": a["name"],
            "type": a["type"],

            "x_initial": a["x"],
            "x_optimized": b["x"],
            "dx": dx,

            "y_initial": a["y"],
            "y_optimized": b["y"],
            "dy": dy,

            "scale_x_initial": a["scale_x"],
            "scale_x_optimized": b["scale_x"],
            "dscale_x": dsx,

            "scale_y_initial": a["scale_y"],
            "scale_y_optimized": b["scale_y"],
            "dscale_y": dsy,

            "hit_x_bound": abs(dx) >= 0.98 * xy_bound,
            "hit_y_bound": abs(dy) >= 0.98 * xy_bound,
            "hit_scale_x_bound": abs(dsx) >= 0.98 * sx_bound,
            "hit_scale_y_bound": False if sy_bound is None else abs(dsy) >= 0.98 * sy_bound,
        }

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main():
    objects, real_yaml, dist_field, R_global, t_global = load_inputs()

    required_cols = {
        "name", "type", "x", "y", "z", "rot_z",
        "scale_x", "scale_y", "scale_z"
    }

    missing = required_cols - set(objects.columns)
    if missing:
        raise ValueError(f"objects_initial.csv is missing columns: {missing}")

    sampling_configs = build_sampling_configs(objects, step=BOUNDARY_STEP)

    initial_params = pack_params(objects)
    lower, upper = build_bounds(objects)

    print("============================================================")
    print("07_optimize_objects.py")
    print("============================================================")
    print(f"Number of objects: {len(objects)}")
    print(f"Number of parameters: {len(initial_params)}")
    print(f"Boundary sampling step: {BOUNDARY_STEP} m")
    print(f"Wall bounds: x/y +/- {WALL_XY_BOUND} m, length +/- {WALL_LENGTH_BOUND} m")
    print(f"Column bounds: x/y +/- {COLUMN_XY_BOUND} m, size +/- {COLUMN_SIZE_BOUND} m")
    print("Global transform is fixed and loaded from:", GLOBAL_TF_PATH)
    print("Residual size is fixed by precomputed boundary sampling counts.")
    print("")

    def residual_function(params):
        df = unpack_params(params, objects)

        sim_points = objects_to_boundary_points(df, sampling_configs)

        sim_points_real_frame = apply_transform(
            sim_points,
            R_global,
            t_global
        )

        d = sample_distance(
            sim_points_real_frame,
            dist_field,
            real_yaml
        )

        p = prior_residuals(
            params,
            initial_params,
            objects
        )

        residuals = np.concatenate([
            W_CHAMFER * d,
            p,
        ])

        return residuals

    # Check fixed residual length before optimization
    r0 = residual_function(initial_params)
    r1 = residual_function(initial_params + np.random.normal(0.0, 1e-5, size=initial_params.shape))

    if len(r0) != len(r1):
        raise RuntimeError(
            f"Residual size is not fixed: len(r0)={len(r0)}, len(r1)={len(r1)}"
        )

    print(f"Fixed residual length: {len(r0)}")
    print("")

    initial_mean, initial_median, initial_p90 = compute_mean_object_distance(
        objects,
        sampling_configs,
        R_global,
        t_global,
        dist_field,
        real_yaml
    )

    print("Initial object-to-real distance:")
    print(f"  mean   = {initial_mean:.6f} m")
    print(f"  median = {initial_median:.6f} m")
    print(f"  p90    = {initial_p90:.6f} m")
    print("")
    print("Running optimization...")

    result = least_squares(
        residual_function,
        initial_params,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.10,
        x_scale="jac",
        diff_step=1e-3,
        verbose=2,
        max_nfev=MAX_NFEV,
    )

    optimized_objects = unpack_params(result.x, objects)

    final_mean, final_median, final_p90 = compute_mean_object_distance(
        optimized_objects,
        sampling_configs,
        R_global,
        t_global,
        dist_field,
        real_yaml
    )

    print("")
    print("Optimization finished.")
    print("Success:", result.success)
    print("Message:", result.message)
    print("")
    print("Final object-to-real distance:")
    print(f"  mean   = {final_mean:.6f} m")
    print(f"  median = {final_median:.6f} m")
    print(f"  p90    = {final_p90:.6f} m")
    print("")

    if initial_mean > 1e-9:
        improvement = (initial_mean - final_mean) / initial_mean * 100.0
        print(f"Mean distance improvement: {improvement:.2f}%")

    optimized_objects.to_csv(OUTPUT_OBJECTS_CSV, index=False)

    delta_df = make_delta_table(objects, optimized_objects)
    delta_df.to_csv(OUTPUT_DELTA_CSV, index=False)

    print("")
    print("Saved:")
    print(f"  {OUTPUT_OBJECTS_CSV}")
    print(f"  {OUTPUT_DELTA_CSV}")

    print("")
    print("Object changes:")
    print(delta_df[[
        "name", "type", "dx", "dy", "dscale_x", "dscale_y",
        "hit_x_bound", "hit_y_bound", "hit_scale_x_bound", "hit_scale_y_bound"
    ]].to_string(index=False))

    n_hit = (
        delta_df["hit_x_bound"].sum() +
        delta_df["hit_y_bound"].sum() +
        delta_df["hit_scale_x_bound"].sum() +
        delta_df["hit_scale_y_bound"].sum()
    )

    print("")
    if n_hit > 0:
        print("Warning:")
        print(f"  {n_hit} parameter(s) hit their optimization bounds.")
        print("  If the visual result is reasonable, you may slightly relax the bounds.")
        print("  If the visual result is unreasonable, increase prior weights or reduce bounds.")
    else:
        print("No parameters hit the bounds. This is usually a stable result.")


if __name__ == "__main__":
    main()