import argparse
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import boundary_to_world_points
from geometry_model import rectangle_boundary_points, apply_transform


# ============================================================
# Default paths
# ============================================================

REAL_BOUNDARY_PATH = "output/real_boundary.png"
REAL_YAML_PATH = "data/mapnew.yaml"
GLOBAL_TF_PATH = "output/global_transform.npz"

DEFAULT_BASELINE_CSV = "data/objects_initial.csv"
DEFAULT_OBJECTS_CSV = "output/objects_optimized.csv"
DEFAULT_CLOSURE_CSV = "data/closure_constraints.csv"

BOUNDARY_STEP = 0.05
TRIM_PERCENTILE = 95.0


# ============================================================
# Geometry helpers
# ============================================================

def wall_endpoints(row):
    x = float(row["x"])
    y = float(row["y"])
    length = float(row["scale_x"])
    theta = np.deg2rad(float(row["rot_z"]))

    direction = np.array([
        np.cos(theta),
        np.sin(theta),
    ], dtype=np.float64)

    center = np.array([x, y], dtype=np.float64)

    start = center - 0.5 * length * direction
    end = center + 0.5 * length * direction

    return start, end


def get_endpoint(row, which):
    start, end = wall_endpoints(row)

    if which == "start":
        return start
    elif which == "end":
        return end
    else:
        raise ValueError(f"Invalid endpoint: {which}")


def compute_closure_gaps(objects_df, closure_df):
    wall_lookup = {
        row["name"]: row
        for _, row in objects_df.iterrows()
        if row["type"] == "wall"
    }

    rows = []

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

        gap = np.linalg.norm(pa - pb)

        rows.append({
            "wall_a": wall_a,
            "end_a": end_a,
            "wall_b": wall_b,
            "end_b": end_b,
            "weight": weight,
            "gap_m": gap,
        })

    return pd.DataFrame(rows)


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

    p_trim = np.percentile(d, TRIM_PERCENTILE)
    d_trim = d[d <= p_trim]

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
        "hausdorff": float(np.max(d)),
        "trimmed_mean_p95": float(np.mean(d_trim)),
    }


def compute_one_way_metrics(sim_points_real, real_points):
    d = nearest_distances(sim_points_real, real_points)
    return summarize_distances(d), d


def compute_symmetric_metrics(sim_points_real, real_points):
    d_sim_to_real = nearest_distances(sim_points_real, real_points)
    d_real_to_sim = nearest_distances(real_points, sim_points_real)

    mean_chamfer = 0.5 * (
        np.mean(d_sim_to_real) +
        np.mean(d_real_to_sim)
    )

    hausdorff = max(
        np.max(d_sim_to_real),
        np.max(d_real_to_sim)
    )

    p95_sim = np.percentile(d_sim_to_real, TRIM_PERCENTILE)
    p95_real = np.percentile(d_real_to_sim, TRIM_PERCENTILE)

    trimmed_sim = d_sim_to_real[d_sim_to_real <= p95_sim]
    trimmed_real = d_real_to_sim[d_real_to_sim <= p95_real]

    trimmed_chamfer = 0.5 * (
        np.mean(trimmed_sim) +
        np.mean(trimmed_real)
    )

    return {
        "symmetric_mean_chamfer": float(mean_chamfer),
        "symmetric_trimmed_chamfer_p95": float(trimmed_chamfer),
        "symmetric_hausdorff": float(hausdorff),
    }


def print_metric_block(title, metrics):
    print(title)
    print(f"  mean                 = {metrics['mean']:.6f} m")
    print(f"  median               = {metrics['median']:.6f} m")
    print(f"  p90                  = {metrics['p90']:.6f} m")
    print(f"  p95                  = {metrics['p95']:.6f} m")
    print(f"  trimmed_mean_p95     = {metrics['trimmed_mean_p95']:.6f} m")
    print(f"  hausdorff            = {metrics['hausdorff']:.6f} m")


def closure_summary(gaps_df):
    return {
        "mean_closure_gap": float(gaps_df["gap_m"].mean()),
        "median_closure_gap": float(gaps_df["gap_m"].median()),
        "max_closure_gap": float(gaps_df["gap_m"].max()),
        "p90_closure_gap": float(np.percentile(gaps_df["gap_m"], 90)),
    }


def print_closure_block(title, summary):
    print(title)
    print(f"  mean closure gap   = {summary['mean_closure_gap']:.6f} m")
    print(f"  median closure gap = {summary['median_closure_gap']:.6f} m")
    print(f"  p90 closure gap    = {summary['p90_closure_gap']:.6f} m")
    print(f"  max closure gap    = {summary['max_closure_gap']:.6f} m")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--baseline_csv",
        default=DEFAULT_BASELINE_CSV,
        help="Baseline object CSV. Default: data/objects_initial.csv"
    )

    parser.add_argument(
        "--objects_csv",
        default=DEFAULT_OBJECTS_CSV,
        help="Evaluated object CSV. Default: output/objects_optimized.csv"
    )

    parser.add_argument(
        "--closure_csv",
        default=DEFAULT_CLOSURE_CSV,
        help="Closure constraint CSV."
    )

    parser.add_argument(
        "--tag",
        default="optimized",
        help="Tag for output filenames."
    )

    args = parser.parse_args()

    print("============================================================")
    print("09_evaluate.py")
    print("============================================================")
    print(f"Baseline CSV : {args.baseline_csv}")
    print(f"Objects CSV  : {args.objects_csv}")
    print(f"Closure CSV  : {args.closure_csv}")
    print(f"Tag          : {args.tag}")
    print("")

    real_points = boundary_to_world_points(
        REAL_BOUNDARY_PATH,
        REAL_YAML_PATH,
    )

    real_points = downsample(real_points, max_points=60000)

    baseline_objects = pd.read_csv(args.baseline_csv)
    eval_objects = pd.read_csv(args.objects_csv)

    tf = np.load(GLOBAL_TF_PATH)
    R = tf["R"]
    t = tf["t"]

    baseline_pts = objects_to_points(baseline_objects, step=BOUNDARY_STEP)
    eval_pts = objects_to_points(eval_objects, step=BOUNDARY_STEP)

    baseline_pts_real = apply_transform(baseline_pts, R, t)
    eval_pts_real = apply_transform(eval_pts, R, t)

    # --------------------------------------------------------
    # One-way metrics
    # --------------------------------------------------------

    baseline_metrics, _ = compute_one_way_metrics(
        baseline_pts_real,
        real_points,
    )

    eval_metrics, _ = compute_one_way_metrics(
        eval_pts_real,
        real_points,
    )

    print("Main metric: one-way distance")
    print("Definition: evaluated object boundary -> real LiDAR map boundary")
    print("")

    print_metric_block("Baseline:", baseline_metrics)
    print("")
    print_metric_block("Evaluated:", eval_metrics)
    print("")

    mean_improvement = (
        (baseline_metrics["mean"] - eval_metrics["mean"]) /
        max(baseline_metrics["mean"], 1e-9) * 100.0
    )

    trimmed_improvement = (
        (baseline_metrics["trimmed_mean_p95"] - eval_metrics["trimmed_mean_p95"]) /
        max(baseline_metrics["trimmed_mean_p95"], 1e-9) * 100.0
    )

    print("One-way distance improvement:")
    print(f"  mean improvement             = {mean_improvement:.2f}%")
    print(f"  trimmed mean p95 improvement = {trimmed_improvement:.2f}%")

    # --------------------------------------------------------
    # Symmetric metrics
    # --------------------------------------------------------

    sym_baseline = compute_symmetric_metrics(
        baseline_pts_real,
        real_points,
    )

    sym_eval = compute_symmetric_metrics(
        eval_pts_real,
        real_points,
    )

    print("")
    print("Reference metric: symmetric Chamfer")
    print("Note: This can be pessimistic because real map contains structures not modeled in sim.")
    print("")
    print("Baseline:")
    print(f"  symmetric_mean_chamfer        = {sym_baseline['symmetric_mean_chamfer']:.6f} m")
    print(f"  symmetric_trimmed_chamfer_p95 = {sym_baseline['symmetric_trimmed_chamfer_p95']:.6f} m")
    print(f"  symmetric_hausdorff           = {sym_baseline['symmetric_hausdorff']:.6f} m")
    print("")
    print("Evaluated:")
    print(f"  symmetric_mean_chamfer        = {sym_eval['symmetric_mean_chamfer']:.6f} m")
    print(f"  symmetric_trimmed_chamfer_p95 = {sym_eval['symmetric_trimmed_chamfer_p95']:.6f} m")
    print(f"  symmetric_hausdorff           = {sym_eval['symmetric_hausdorff']:.6f} m")

    # --------------------------------------------------------
    # Closure metrics
    # --------------------------------------------------------

    closure_available = os.path.exists(args.closure_csv)

    if closure_available:
        closure_df = pd.read_csv(args.closure_csv)

        baseline_gaps = compute_closure_gaps(baseline_objects, closure_df)
        eval_gaps = compute_closure_gaps(eval_objects, closure_df)

        baseline_closure_summary = closure_summary(baseline_gaps)
        eval_closure_summary = closure_summary(eval_gaps)

        print("")
        print("Closure metric:")
        print_closure_block("Baseline closure:", baseline_closure_summary)
        print("")
        print_closure_block("Evaluated closure:", eval_closure_summary)

        closure_improvement = (
            (baseline_closure_summary["mean_closure_gap"] - eval_closure_summary["mean_closure_gap"]) /
            max(baseline_closure_summary["mean_closure_gap"], 1e-9) * 100.0
        )

        max_closure_improvement = (
            (baseline_closure_summary["max_closure_gap"] - eval_closure_summary["max_closure_gap"]) /
            max(baseline_closure_summary["max_closure_gap"], 1e-9) * 100.0
        )

        print("")
        print("Closure gap improvement:")
        print(f"  mean closure gap improvement = {closure_improvement:.2f}%")
        print(f"  max closure gap improvement  = {max_closure_improvement:.2f}%")

        baseline_gaps.to_csv(
            f"output/09_closure_gaps_baseline_{args.tag}.csv",
            index=False,
        )

        eval_gaps.to_csv(
            f"output/09_closure_gaps_evaluated_{args.tag}.csv",
            index=False,
        )

        print("")
        print("Largest evaluated closure gaps:")
        print(
            eval_gaps.sort_values("gap_m", ascending=False)
            .head(10)
            .to_string(index=False)
        )

    else:
        baseline_closure_summary = {}
        eval_closure_summary = {}

        print("")
        print("Closure metric skipped because closure CSV was not found.")

    # --------------------------------------------------------
    # Save global metrics
    # --------------------------------------------------------

    baseline_row = {
        "stage": "baseline",
        **baseline_metrics,
        **sym_baseline,
        **baseline_closure_summary,
    }

    eval_row = {
        "stage": "evaluated",
        **eval_metrics,
        **sym_eval,
        **eval_closure_summary,
    }

    metrics_df = pd.DataFrame([baseline_row, eval_row])

    metrics_path = f"output/09_evaluation_metrics_{args.tag}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print("")
    print(f"Saved: {metrics_path}")

    # --------------------------------------------------------
    # Object-level metrics
    # --------------------------------------------------------

    baseline_by_obj = objects_to_points_by_object(
        baseline_objects,
        step=BOUNDARY_STEP,
    )

    eval_by_obj = objects_to_points_by_object(
        eval_objects,
        step=BOUNDARY_STEP,
    )

    rows = []

    for _, row in eval_objects.iterrows():
        name = row["name"]
        obj_type = row["type"]

        if name not in baseline_by_obj:
            continue

        pts_b = apply_transform(baseline_by_obj[name], R, t)
        pts_e = apply_transform(eval_by_obj[name], R, t)

        d_b = nearest_distances(pts_b, real_points)
        d_e = nearest_distances(pts_e, real_points)

        mb = summarize_distances(d_b)
        me = summarize_distances(d_e)

        rows.append({
            "name": name,
            "type": obj_type,
            "baseline_mean": mb["mean"],
            "evaluated_mean": me["mean"],
            "mean_improvement_percent": (
                (mb["mean"] - me["mean"]) /
                max(mb["mean"], 1e-9) * 100.0
            ),
            "baseline_p90": mb["p90"],
            "evaluated_p90": me["p90"],
            "baseline_trimmed_mean_p95": mb["trimmed_mean_p95"],
            "evaluated_trimmed_mean_p95": me["trimmed_mean_p95"],
        })

    object_metrics_df = pd.DataFrame(rows)

    object_metrics_path = f"output/09_object_level_metrics_{args.tag}.csv"
    object_metrics_df.to_csv(object_metrics_path, index=False)

    print(f"Saved: {object_metrics_path}")

    print("")
    print("Object-level summary:")
    print(
        object_metrics_df[[
            "name",
            "type",
            "baseline_mean",
            "evaluated_mean",
            "mean_improvement_percent",
            "baseline_p90",
            "evaluated_p90",
        ]].to_string(index=False)
    )

    print("")
    print("Recommended interpretation:")
    print("  1. For your simplified sim map, one-way distance is the main alignment metric.")
    print("  2. Closure gap evaluates whether the wall topology is physically closed.")
    print("  3. After closure repair, Chamfer distance may slightly increase, but closure gap should decrease.")
    print("  4. The final result should be selected by both visual inspection and quantitative metrics.")


if __name__ == "__main__":
    main()