import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from geometry_model import rectangle_boundary_points, apply_transform


GLOBAL_TF_PATH = "output/global_transform.npz"


def wall_endpoints(row):
    x = float(row["x"])
    y = float(row["y"])
    length = float(row["scale_x"])
    theta = np.deg2rad(float(row["rot_z"]))

    d = np.array([
        np.cos(theta),
        np.sin(theta),
    ], dtype=np.float64)

    center = np.array([x, y], dtype=np.float64)

    start = center - 0.5 * length * d
    end = center + 0.5 * length * d

    return start, end


def get_endpoint(row, which):
    start, end = wall_endpoints(row)

    if which == "start":
        return start
    elif which == "end":
        return end
    else:
        raise ValueError(f"Invalid endpoint name: {which}")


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
    parser.add_argument("--closure_csv", default="data/closure_constraints.csv")
    parser.add_argument("--tag", default="closure_check")
    args = parser.parse_args()

    objects = pd.read_csv(args.objects_csv)
    closure_df = pd.read_csv(args.closure_csv)

    tf = np.load(GLOBAL_TF_PATH)
    R = tf["R"]
    t = tf["t"]

    wall_lookup = {
        row["name"]: row
        for _, row in objects.iterrows()
        if row["type"] == "wall"
    }

    rows = []

    fig, ax = plt.subplots(figsize=(12, 12))

    # Draw walls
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

        ax.scatter(start_real[0], start_real[1], s=35, marker="o")
        ax.scatter(end_real[0], end_real[1], s=35, marker="x")

        ax.text(
            start_real[0],
            start_real[1],
            f"{row['name']}:S",
            fontsize=7,
        )

        ax.text(
            end_real[0],
            end_real[1],
            f"{row['name']}:E",
            fontsize=7,
        )

    # Draw closure connections
    for idx, c in closure_df.iterrows():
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

        pa_real = apply_transform(pa.reshape(1, 2), R, t)[0]
        pb_real = apply_transform(pb.reshape(1, 2), R, t)[0]

        gap = np.linalg.norm(pa - pb)

        rows.append({
            "idx": idx,
            "wall_a": wall_a,
            "end_a": end_a,
            "wall_b": wall_b,
            "end_b": end_b,
            "weight": weight,
            "gap_m": gap,
        })

        ax.plot(
            [pa_real[0], pb_real[0]],
            [pa_real[1], pb_real[1]],
            linestyle="--",
            linewidth=1.0,
        )

        mid = 0.5 * (pa_real + pb_real)

        ax.text(
            mid[0],
            mid[1],
            f"{idx}: {gap:.2f}m",
            fontsize=7,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3)
    ax.set_title("Closure Constraints Check")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    output_fig = f"output/11_closure_constraints_{args.tag}.png"
    plt.tight_layout()
    plt.savefig(output_fig, dpi=300)
    plt.close(fig)

    gap_df = pd.DataFrame(rows)
    output_csv = f"output/11_closure_constraints_{args.tag}.csv"
    gap_df.to_csv(output_csv, index=False)

    print(f"Saved: {output_fig}")
    print(f"Saved: {output_csv}")
    print("")
    print("Largest closure gaps:")
    print(
        gap_df.sort_values("gap_m", ascending=False)
        .head(20)
        .to_string(index=False)
    )
    print("")
    print("Check rule:")
    print("  If a dashed line crosses the room or connects the wrong corner,")
    print("  then the start/end pair in data/closure_constraints.csv is wrong.")


if __name__ == "__main__":
    main()