import os
import yaml
import cv2
import numpy as np


# ============================================================
# YAML / image utilities
# ============================================================

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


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


def pixel_to_world(xs, ys, height, resolution, origin):
    origin_x, origin_y, _ = origin

    xw = origin_x + xs * resolution
    yw = origin_y + (height - ys) * resolution

    return np.stack([xw, yw], axis=1)


def map_boundary_points(map_path, yaml_path, threshold=80, max_points=None, seed=0):
    """
    Extract occupied pixels from a 2D occupancy map and convert them to world coordinates.
    For LiDAR occupancy maps, occupied pixels can be used as the 2D reference boundary.
    """
    img = load_gray(map_path)
    map_yaml = load_yaml(yaml_path)

    occ = img < threshold

    ys, xs = np.where(occ)

    points = pixel_to_world(
        xs=xs,
        ys=ys,
        height=img.shape[0],
        resolution=map_yaml["resolution"],
        origin=map_yaml["origin"]
    )

    if max_points is not None:
        points = downsample_points(points, max_points=max_points, seed=seed)

    return points


# ============================================================
# PCD utilities
# ============================================================

def parse_pcd_header(path):
    header_lines = []
    header_bytes = 0

    with open(path, "rb") as f:
        while True:
            line = f.readline()

            if not line:
                raise ValueError("Invalid PCD file: DATA line not found.")

            header_bytes += len(line)

            line_str = line.decode("utf-8", errors="ignore").strip()
            header_lines.append(line_str)

            if line_str.startswith("DATA"):
                break

    header = {}

    for line in header_lines:
        if len(line) == 0 or line.startswith("#"):
            continue

        parts = line.split()
        key = parts[0]

        if key in ["FIELDS", "TYPE"]:
            header[key] = parts[1:]
        elif key in ["SIZE", "COUNT"]:
            header[key] = [int(x) for x in parts[1:]]
        elif key in ["WIDTH", "HEIGHT", "POINTS"]:
            header[key] = int(parts[1])
        elif key == "DATA":
            header[key] = parts[1]
        else:
            header[key] = parts[1:]

    header["HEADER_BYTES"] = header_bytes

    return header


def decode_rgb_float(rgb_float_array):
    """
    PCL often stores RGB as a packed float32.
    This function reinterprets the float32 bits as uint32 and decodes R, G, B.
    """
    rgb_uint = rgb_float_array.astype(np.float32).copy().view(np.uint32)

    r = ((rgb_uint >> 16) & 255).astype(np.uint8)
    g = ((rgb_uint >> 8) & 255).astype(np.uint8)
    b = (rgb_uint & 255).astype(np.uint8)

    return np.stack([r, g, b], axis=1)


def read_pcd_xyzrgb(path):
    """
    Read binary PCD with fields x y z rgb.

    This implementation is designed for the uploaded VSLAM PCD:
        FIELDS x y z rgb
        TYPE   F F F F
        DATA   binary
    """
    header = parse_pcd_header(path)

    fields = header["FIELDS"]
    data_type = header["DATA"]
    points = header["POINTS"]

    if data_type != "binary":
        raise NotImplementedError("Only binary PCD is supported in this script.")

    for required in ["x", "y", "z", "rgb"]:
        if required not in fields:
            raise ValueError(f"PCD must contain field: {required}")

    with open(path, "rb") as f:
        f.seek(header["HEADER_BYTES"])
        raw = f.read()

    arr = np.frombuffer(raw, dtype=np.float32)

    num_fields = len(fields)

    if arr.size != points * num_fields:
        raise ValueError(
            f"Unexpected PCD data size. Got {arr.size}, expected {points * num_fields}."
        )

    arr = arr.reshape(points, num_fields)

    x_idx = fields.index("x")
    y_idx = fields.index("y")
    z_idx = fields.index("z")
    rgb_idx = fields.index("rgb")

    xyz = arr[:, [x_idx, y_idx, z_idx]].astype(np.float64)
    colors = decode_rgb_float(arr[:, rgb_idx])

    valid = np.isfinite(xyz).all(axis=1)

    xyz = xyz[valid]
    colors = colors[valid]

    return xyz, colors, header


def save_npz_pointcloud(path, xyz, colors):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, xyz=xyz, colors=colors)


def load_npz_pointcloud(path):
    data = np.load(path)
    return data["xyz"], data["colors"]


def save_ply_xyzrgb(path, xyz, colors):
    """
    Save point cloud as ASCII PLY.
    It can be opened by CloudCompare, MeshLab, or Open3D.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    xyz = np.asarray(xyz, dtype=np.float64)
    colors = np.clip(colors, 0, 255).astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(xyz, colors):
            f.write(
                f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


# ============================================================
# Sampling / transform utilities
# ============================================================

def downsample_points(points, max_points=100000, seed=0):
    if len(points) <= max_points:
        return points

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=max_points, replace=False)

    return points[idx]


def downsample_xyzrgb(xyz, colors, max_points=100000, seed=0):
    if len(xyz) <= max_points:
        return xyz, colors

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), size=max_points, replace=False)

    return xyz[idx], colors[idx]


def estimate_similarity_2d(src, dst, force_scale_1=False):
    """
    Estimate 2D similarity transform:

        dst = s * R @ src + t

    src: Nx2 points in VSLAM frame
    dst: Nx2 corresponding points in map / digital twin frame

    If force_scale_1=True:
        estimate rigid transform with s = 1.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    if src.shape != dst.shape:
        raise ValueError("src and dst must have the same shape.")

    if src.shape[0] < 2:
        raise ValueError("At least two point pairs are required.")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)

    src_c = src - src_mean
    dst_c = dst - dst_mean

    H = src_c.T @ dst_c / src.shape[0]

    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    if force_scale_1:
        scale = 1.0
    else:
        var_src = np.sum(src_c ** 2) / src.shape[0]
        scale = np.sum(S) / var_src

    t = dst_mean - scale * (R @ src_mean)

    return scale, R, t


def apply_similarity_2d_to_xyz(
    xyz,
    scale,
    R2,
    t2,
    floor_z_raw=None,
    floor_z_dt=0.0
):
    """
    Apply 2D similarity transform to x-y and scale/shift z.

        xy_dt = scale * R2 @ xy_vslam + t2

    If floor_z_raw is given:
        z_dt = scale * (z_vslam - floor_z_raw) + floor_z_dt
    else:
        z_dt = scale * z_vslam
    """
    xy = xyz[:, :2]

    xy_dt = (scale * (R2 @ xy.T)).T + t2

    if floor_z_raw is None:
        z_dt = scale * xyz[:, 2]
    else:
        z_dt = scale * (xyz[:, 2] - floor_z_raw) + floor_z_dt

    return np.column_stack([xy_dt[:, 0], xy_dt[:, 1], z_dt])


def make_transform_matrix_4x4(scale, R2, t2, floor_z_raw=0.0, floor_z_dt=0.0):
    """
    Construct 4x4 transform matrix.

    This is a similarity transform when scale != 1.

        [x_dt]   [sR00 sR01 0 tx] [x_v]
        [y_dt] = [sR10 sR11 0 ty] [y_v]
        [z_dt]   [0    0    s tz] [z_v]
        [1   ]   [0    0    0  1] [1  ]

    where:
        tz = floor_z_dt - scale * floor_z_raw
    """
    T = np.eye(4, dtype=np.float64)

    T[0:2, 0:2] = scale * R2
    T[0:2, 3] = t2

    T[2, 2] = scale
    T[2, 3] = floor_z_dt - scale * floor_z_raw

    return T


def rotate_points_left_90_xy(points_xy):
    """
    For paper visualization only.
    Rotate x-y points 90 degrees counter-clockwise.
    """
    out = np.zeros_like(points_xy)
    out[:, 0] = -points_xy[:, 1]
    out[:, 1] =  points_xy[:, 0]

    return out