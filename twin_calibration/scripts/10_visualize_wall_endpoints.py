import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from geometry_model import rectangle_boundary_points, apply_transform


GLOBAL_TF_PATH = "output/global_transform.npz"
OUTPUT_DIR = "output"


def wall_endpoints(row):
    """
    Compute start/end endpoints of a wall in sim coordinate.

    start = center - length/2 * direction
    end   = center + length/2 * direction
    """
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


def object_boundary_points(row, step=0.05):
    return rectangle_boundary_points(
        x=float(row["x"]),
        y=float(row["y"]),
        length=float(row["scale_x"]),
        width=float(row["scale_y"]),
        theta_deg=float(row["rot_z"]),
        step=step,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects_csv", default="output/objects_optimized.csv")
    parser.add_argument("--tag", default="endpoint_check")
    args = parser.parse_args()

    objects = pd.read_csv(args.objects_csv)

    tf = np.load(GLOBAL_TF_PATH)
    R = tf["R"]
    t = tf["t"]

    fig, ax = plt.subplots(figsize=(12, 12))

    for _, row in objects.iterrows():
        if row["type"] != "wall":
            continue

        pts = object_boundary_points(row, step=0.05)
        pts_real = apply_transform(pts, R, t)

        ax.plot(
            pts_real[:, 0],
            pts_real[:, 1],
            linewidth=1.0,
        )

        start, end = wall_endpoints(row)

        start_real = apply_transform(start.reshape(1, 2), R, t)[0]
        end_real = apply_transform(end.reshape(1, 2), R, t)[0]

        ax.scatter(start_real[0], start_real[1], s=40, marker="o")
        ax.scatter(end_real[0], end_real[1], s=40, marker="x")

        ax.text(
            start_real[0],
            start_real[1],
            f"{row['name']}:start",
            fontsize=7,
        )

        ax.text(
            end_real[0],
            end_real[1],
            f"{row['name']}:end",
            fontsize=7,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3)
    ax.set_title("Wall Endpoint Labels: start / end")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    output_path = f"{OUTPUT_DIR}/10_wall_endpoints_{args.tag}.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {output_path}")
    print("")
    print("Legend:")
    print("  circle marker = start endpoint")
    print("  x marker      = end endpoint")
    print("")
    print("Use this figure to verify data/closure_constraints.csv.")


if __name__ == "__main__":
    main()