import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

from common import load_yaml, world_to_pixel
from geometry_model import apply_transform


# ============================================================
# Paths
# ============================================================

INPUT_OBJECTS_CSV = "output/objects_optimized.csv"
CLOSURE_CSV = "data/closure_constraints.csv"

REAL_YAML_PATH = "data/mapnew.yaml"
DIST_FIELD_PATH = "output/real_distance_field_m.npy"
GLOBAL_TF_PATH = "output/global_transform.npz"

OUTPUT_OBJECTS_CSV = "output/objects_optimized_closed.csv"
OUTPUT_DELTA_CSV = "output/objects_optimization_closed_delta.csv"


# ============================================================
# Configuration
# ============================================================

# This stage is a repair stage, so bounds should be smaller than previous step.
WALL_XY_BOUND = 0.35
WALL_LENGTH_BOUND = 1.8

MIN_WALL_LENGTH = 0.20

BOUNDARY_STEP = 0.05
MAX_DISTANCE_CLIP = 1.00

# Loss weights
W_CHAMFER = 1.0
W_PRIOR_XY = 0.25
W_PRIOR_LENGTH = 0.15

# Closure weight.
# If gaps remain large, increase this value.
# If walls move too much away from real boundary, decrease this value.
W_CLOSURE = 8.0

MAX_NFEV = 200

# Optional:
# If some walls should not move during closure repair, put their names here.
# Example:
# FIXED_WALLS = ["Wall_11", "Wall_13"]
FIXED_WALLS = ["Wall_21"]


# ============================================================
# Geometry helpers
# ============================================================

def wall_endpoints(row):
    x = float(row["x"])
    y = float(row["y"])
    length = float(row["scale_x"])
    theta = np.deg2rad(float(row["rot_z"]))

    d = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    c = np.array([x, y], dtype=np.float64)

    start = c - 0.5 * length * d
    end = c + 0.5 * length * d

    return start, end


def get_endpoint(row, which):
    start, end = wall_endpoints(row)

    if which == "start":
        return start
    elif which == "end":
        return end
    else:
        raise ValueError(f"endpoint must be 'start' or 'end', got {which}")


def rectangle_boundary_points_fixed_count(
    x,
    y,
    length,
    width,
    theta_deg,
    n_length,
    n_width,
):
    length = float(length)
    width = float(width)

    half_l = length / 2.0
    half_w = width / 2.0

    p00 = np.array([-half_l, -half_w])
    p10 = np.array([ half_l, -half_w])
    p11 = np.array([ half_l,  half_w])
    p01 = np.array([-half_l,  half_w])

    pts = []

    for a in np.linspace(0.0, 1.0, n_length):
        pts.append((1.0 - a) * p00 + a * p10)

    for a in np.linspace(0.0, 1.0, n_width):
        pts.append((1.0 - a) * p10 + a * p11)

    for a in np.linspace(0.0, 1.0, n_length):
        pts.append((1.0 - a) * p11 + a * p01)

    for a in np.linspace(0.0, 1.0, n_width):
        pts.append((1.0 - a) * p01 + a * p00)

    pts = np.array(pts, dtype=np.float64)

    theta = np.deg2rad(theta_deg)
    c = np.cos(theta)
    s = np.sin(theta)

    R = np.array([
        [c, -s],
        [s,  c],
    ], dtype=np.float64)

    t = np.array([x, y], dtype=np.float64)

    return (R @ pts.T).T + t


def build_sampling_configs(df, step=0.05):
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


def objects_to_boundary_points(df, sampling_configs):
    all_pts = []

    for _, row in df.iterrows():
        pts = rectangle_boundary_points_fixed_count(
            x=float(row["x"]),
            y=float(row["y"]),
            length=float(row["scale_x"]),
            width=float(row["scale_y"]),
            theta_deg=float(row["rot_z"]),
            n_length=sampling_configs[row["name"]]["n_length"],
            n_width=sampling_configs[row["name"]]["n_width"],
        )
        all_pts.append(pts)

    return np.vstack(all_pts)


# ============================================================
# Parameter packing
# ============================================================

def is_optimized_wall(row):
    return row["type"] == "wall" and row["name"] not in FIXED_WALLS


def pack_params(df):
    params = []

    for _, row in df.iterrows():
        if is_optimized_wall(row):
            params.extend([
                float(row["x"]),
                float(row["y"]),
                float(row["scale_x"]),
            ])

    return np.array(params, dtype=np.float64)


def unpack_params(params, df_template):
    df = df_template.copy()
    idx = 0

    for i, row in df.iterrows():
        if is_optimized_wall(row):
            df.at[i, "x"] = params[idx]
            df.at[i, "y"] = params[idx + 1]
            df.at[i, "scale_x"] = params[idx + 2]
            idx += 3

    return df


def build_bounds(df):
    lower = []
    upper = []

    for _, row in df.iterrows():
        if is_optimized_wall(row):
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

    return np.array(lower, dtype=np.float64), np.array(upper, dtype=np.float64)


# ============================================================
# Distance sampling
# ============================================================

def sample_distance(points_world, dist_field, real_yaml):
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
            order=1,
            mode="nearest",
        )

        d[valid] = d_valid

    d = np.clip(d, 0.0, MAX_DISTANCE_CLIP)

    return d


# ============================================================
# Residuals
# ============================================================

def prior_residuals(params, initial_params):
    diff = params - initial_params

    residuals = []

    for i in range(0, len(diff), 3):
        dx = diff[i]
        dy = diff[i + 1]
        dl = diff[i + 2]

        residuals.extend([
            W_PRIOR_XY * dx,
            W_PRIOR_XY * dy,
            W_PRIOR_LENGTH * dl,
        ])

    return np.array(residuals, dtype=np.float64)


def closure_residuals(df, closure_df):
    residuals = []

    wall_lookup = {
        row["name"]: row
        for _, row in df.iterrows()
        if row["type"] == "wall"
    }

    for _, c in closure_df.iterrows():
        wall_a = c["wall_a"]
        end_a = c["end_a"]
        wall_b = c["wall_b"]
        end_b = c["end_b"]
        weight = float(c.get("weight", 1.0))

        if wall_a not in wall_lookup:
            raise ValueError(f"{wall_a} not found in objects.")
        if wall_b not in wall_lookup:
            raise ValueError(f"{wall_b} not found in objects.")

        pa = get_endpoint(wall_lookup[wall_a], end_a)
        pb = get_endpoint(wall_lookup[wall_b], end_b)

        gap = pa - pb

        residuals.extend(
            list(W_CLOSURE * np.sqrt(weight) * gap)
        )

    return np.array(residuals, dtype=np.float64)


def compute_closure_gaps(df, closure_df):
    wall_lookup = {
        row["name"]: row
        for _, row in df.iterrows()
        if row["type"] == "wall"
    }

    rows = []

    for _, c in closure_df.iterrows():
        wall_a = c["wall_a"]
        end_a = c["end_a"]
        wall_b = c["wall_b"]
        end_b = c["end_b"]

        pa = get_endpoint(wall_lookup[wall_a], end_a)
        pb = get_endpoint(wall_lookup[wall_b], end_b)

        gap = np.linalg.norm(pa - pb)

        rows.append({
            "wall_a": wall_a,
            "end_a": end_a,
            "wall_b": wall_b,
            "end_b": end_b,
            "gap_m": gap,
        })

    return pd.DataFrame(rows)


def compute_object_to_real_distance(df, sampling_configs, R, t, dist_field, real_yaml):
    pts = objects_to_boundary_points(df, sampling_configs)
    pts_real = apply_transform(pts, R, t)
    d = sample_distance(pts_real, dist_field, real_yaml)

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
    }


# ============================================================
# Main
# ============================================================

def main():
    objects = pd.read_csv(INPUT_OBJECTS_CSV)
    closure_df = pd.read_csv(CLOSURE_CSV)

    real_yaml = load_yaml(REAL_YAML_PATH)
    dist_field = np.load(DIST_FIELD_PATH)

    tf = np.load(GLOBAL_TF_PATH)
    R = tf["R"]
    t = tf["t"]

    sampling_configs = build_sampling_configs(objects, step=BOUNDARY_STEP)

    initial_params = pack_params(objects)
    lower, upper = build_bounds(objects)

    print("============================================================")
    print("07b_optimize_objects_with_closure.py")
    print("============================================================")
    print(f"Input objects: {INPUT_OBJECTS_CSV}")
    print(f"Closure constraints: {CLOSURE_CSV}")
    print(f"Output objects: {OUTPUT_OBJECTS_CSV}")
    print("")
    print(f"Optimized wall parameters: {len(initial_params)}")
    print(f"Fixed walls: {FIXED_WALLS}")
    print(f"W_CLOSURE = {W_CLOSURE}")
    print("")

    before_dist = compute_object_to_real_distance(
        objects,
        sampling_configs,
        R,
        t,
        dist_field,
        real_yaml,
    )

    before_gaps = compute_closure_gaps(objects, closure_df)

    print("Before closure repair:")
    print(f"  object-to-real mean   = {before_dist['mean']:.6f} m")
    print(f"  object-to-real median = {before_dist['median']:.6f} m")
    print(f"  object-to-real p90    = {before_dist['p90']:.6f} m")
    print(f"  mean closure gap      = {before_gaps['gap_m'].mean():.6f} m")
    print(f"  max closure gap       = {before_gaps['gap_m'].max():.6f} m")
    print("")

    def residual_function(params):
        df = unpack_params(params, objects)

        pts = objects_to_boundary_points(df, sampling_configs)
        pts_real = apply_transform(pts, R, t)

        d = sample_distance(pts_real, dist_field, real_yaml)
        p = prior_residuals(params, initial_params)
        c = closure_residuals(df, closure_df)

        return np.concatenate([
            W_CHAMFER * d,
            p,
            c,
        ])

    print("Running closure-aware optimization...")

    result = least_squares(
        residual_function,
        initial_params,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
        diff_step=1e-3,
        verbose=2,
        max_nfev=MAX_NFEV,
    )

    closed_objects = unpack_params(result.x, objects)

    after_dist = compute_object_to_real_distance(
        closed_objects,
        sampling_configs,
        R,
        t,
        dist_field,
        real_yaml,
    )

    after_gaps = compute_closure_gaps(closed_objects, closure_df)

    print("")
    print("Optimization finished.")
    print("Success:", result.success)
    print("Message:", result.message)
    print("")
    print("After closure repair:")
    print(f"  object-to-real mean   = {after_dist['mean']:.6f} m")
    print(f"  object-to-real median = {after_dist['median']:.6f} m")
    print(f"  object-to-real p90    = {after_dist['p90']:.6f} m")
    print(f"  mean closure gap      = {after_gaps['gap_m'].mean():.6f} m")
    print(f"  max closure gap       = {after_gaps['gap_m'].max():.6f} m")
    print("")

    closed_objects.to_csv(OUTPUT_OBJECTS_CSV, index=False)

    delta_rows = []

    for i in range(len(objects)):
        a = objects.iloc[i]
        b = closed_objects.iloc[i]

        delta_rows.append({
            "name": a["name"],
            "type": a["type"],
            "dx": b["x"] - a["x"],
            "dy": b["y"] - a["y"],
            "dscale_x": b["scale_x"] - a["scale_x"],
            "dscale_y": b["scale_y"] - a["scale_y"],
        })

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(OUTPUT_DELTA_CSV, index=False)

    after_gaps.to_csv("output/closure_gaps_after.csv", index=False)
    before_gaps.to_csv("output/closure_gaps_before.csv", index=False)

    print("Saved:")
    print(f"  {OUTPUT_OBJECTS_CSV}")
    print(f"  {OUTPUT_DELTA_CSV}")
    print("  output/closure_gaps_before.csv")
    print("  output/closure_gaps_after.csv")
    print("")

    print("Largest closure gaps after repair:")
    print(
        after_gaps.sort_values("gap_m", ascending=False)
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()