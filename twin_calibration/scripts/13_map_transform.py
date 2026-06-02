import argparse
import numpy as np
import yaml


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def world_to_pixel(point, map_yaml, image_height):
    """
    Convert ROS map world coordinate to image pixel coordinate.
    """
    resolution = map_yaml["resolution"]
    origin_x, origin_y, _ = map_yaml["origin"]

    xw, yw = point

    px = (xw - origin_x) / resolution
    py = image_height - (yw - origin_y) / resolution

    return np.array([px, py])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--global_tf", default="output/global_transform.npz")
    parser.add_argument("--real_yaml", default="data/mapnew.yaml")
    parser.add_argument("--twin_yaml", default="data/twin_map.yaml")

    parser.add_argument("--real_x", type=float, default=0.0)
    parser.add_argument("--real_y", type=float, default=0.0)

    # 你的 twin_map.png 高度。從你前面輸出可知是 824。
    # 如果之後地圖大小變了，請改成新的高度。
    parser.add_argument("--twin_height", type=int, default=824)

    args = parser.parse_args()

    tf = np.load(args.global_tf)
    R = tf["R"]
    t = tf["t"]

    real_yaml = load_yaml(args.real_yaml)
    twin_yaml = load_yaml(args.twin_yaml)

    p_real = np.array([args.real_x, args.real_y], dtype=float)

    # global_transform: p_real = R @ p_twin + t
    # inverse: p_twin = R.T @ (p_real - t)
    p_twin = R.T @ (p_real - t)

    yaw_twin_to_real = np.arctan2(R[1, 0], R[0, 0])
    yaw_real_to_twin = -yaw_twin_to_real

    print("============================================================")
    print("Map transform query")
    print("============================================================")
    print("")
    print("Stored transform direction:")
    print("  twin_map world -> real_map world")
    print("")
    print("p_real = R @ p_twin + t")
    print("")
    print("R =")
    print(R)
    print("t =", t)
    print("")
    print(f"yaw twin->real = {yaw_twin_to_real:.9f} rad = {np.degrees(yaw_twin_to_real):.6f} deg")
    print(f"yaw real->twin = {yaw_real_to_twin:.9f} rad = {np.degrees(yaw_real_to_twin):.6f} deg")
    print("")
    print("Query:")
    print(f"  real point = ({p_real[0]:.6f}, {p_real[1]:.6f})")
    print("")
    print("Result:")
    print(f"  twin world point = ({p_twin[0]:.6f}, {p_twin[1]:.6f})")
    print("")

    p_twin_pixel = world_to_pixel(
        p_twin,
        twin_yaml,
        args.twin_height
    )

    print("Twin map pixel coordinate:")
    print(f"  pixel x = {p_twin_pixel[0]:.3f}")
    print(f"  pixel y = {p_twin_pixel[1]:.3f}")
    print("")
    print("Note:")
    print("  world coordinate is used by ROS / Isaac map frame.")
    print("  pixel coordinate is used only for image visualization.")


if __name__ == "__main__":
    main()