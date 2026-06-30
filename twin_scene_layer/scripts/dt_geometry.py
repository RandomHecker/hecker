import numpy as np


# ============================================================
# Basic 2D geometry
# ============================================================

def rectangle_corners_2d(x, y, length, width, theta_deg):
    """
    Return four rectangle corners in local object's 2D coordinate frame.

    The rectangle is centered at (x, y).
    length is along local x-axis.
    width is along local y-axis.
    theta_deg is rotation around z-axis.
    """
    theta = np.deg2rad(theta_deg)

    c = np.cos(theta)
    s = np.sin(theta)

    R = np.array([
        [c, -s],
        [s,  c]
    ], dtype=np.float64)

    hl = 0.5 * float(length)
    hw = 0.5 * float(width)

    local = np.array([
        [-hl, -hw],
        [ hl, -hw],
        [ hl,  hw],
        [-hl,  hw],
    ], dtype=np.float64)

    center = np.array([float(x), float(y)], dtype=np.float64)

    return (R @ local.T).T + center


def corners_to_segments(corners):
    """
    Convert four rectangle corners to four boundary segments.
    """
    starts = []
    ends = []

    for i in range(4):
        starts.append(corners[i])
        ends.append(corners[(i + 1) % 4])

    return np.asarray(starts), np.asarray(ends)


def apply_2d_transform(points, R, t):
    """
    Apply 2D rigid transform.
    R: 2x2
    t: 2
    """
    return (R @ points.T).T + t


def sample_segments(starts, ends, step=0.05):
    """
    Sample points along 2D line segments.
    """
    all_points = []

    for a, b in zip(starts, ends):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)

        length = np.linalg.norm(b - a)

        n = max(2, int(np.ceil(length / step)) + 1)

        ts = np.linspace(0.0, 1.0, n)
        pts = (1.0 - ts[:, None]) * a + ts[:, None] * b

        all_points.append(pts)

    if len(all_points) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    return np.vstack(all_points)


def nearest_points_on_segments(points, seg_starts, seg_ends, chunk_size=20000):
    """
    Compute nearest projected point on a set of 2D line segments.

    points: Nx2
    seg_starts: Mx2
    seg_ends: Mx2

    Returns:
        nearest_points: Nx2
        nearest_distances: N
        nearest_segment_index: N
    """
    points = np.asarray(points, dtype=np.float64)
    seg_starts = np.asarray(seg_starts, dtype=np.float64)
    seg_ends = np.asarray(seg_ends, dtype=np.float64)

    n = len(points)
    m = len(seg_starts)

    nearest_points = np.zeros((n, 2), dtype=np.float64)
    nearest_distances = np.full(n, np.inf, dtype=np.float64)
    nearest_segment_index = np.full(n, -1, dtype=np.int64)

    seg_vec = seg_ends - seg_starts
    seg_len2 = np.sum(seg_vec ** 2, axis=1)
    seg_len2 = np.maximum(seg_len2, 1e-12)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)

        p = points[start:end]

        # Shape:
        # p[:, None, :]        -> C x 1 x 2
        # seg_starts[None, :, :] -> 1 x M x 2
        v = p[:, None, :] - seg_starts[None, :, :]

        proj = np.sum(v * seg_vec[None, :, :], axis=2) / seg_len2[None, :]
        proj = np.clip(proj, 0.0, 1.0)

        candidates = seg_starts[None, :, :] + proj[:, :, None] * seg_vec[None, :, :]

        diff = p[:, None, :] - candidates
        dist2 = np.sum(diff ** 2, axis=2)

        idx = np.argmin(dist2, axis=1)
        d = np.sqrt(dist2[np.arange(len(p)), idx])
        nearest = candidates[np.arange(len(p)), idx]

        nearest_points[start:end] = nearest
        nearest_distances[start:end] = d
        nearest_segment_index[start:end] = idx

    return nearest_points, nearest_distances, nearest_segment_index


def build_object_segments_in_map_frame(objects_df, global_R, global_t):
    """
    Convert calibrated Isaac objects into map-frame rectangle boundary segments.

    objects_df is expected to contain:
        name, type, x, y, z, rot_z, scale_x, scale_y, scale_z
    """
    all_starts = []
    all_ends = []
    object_names = []
    object_types = []
    object_z_min = []
    object_z_max = []

    for _, row in objects_df.iterrows():
        name = row["name"]
        obj_type = row["type"]

        corners_sim = rectangle_corners_2d(
            x=float(row["x"]),
            y=float(row["y"]),
            length=float(row["scale_x"]),
            width=float(row["scale_y"]),
            theta_deg=float(row["rot_z"])
        )

        starts_sim, ends_sim = corners_to_segments(corners_sim)

        starts_map = apply_2d_transform(starts_sim, global_R, global_t)
        ends_map = apply_2d_transform(ends_sim, global_R, global_t)

        z_center = float(row["z"])
        scale_z = float(row["scale_z"])

        z_min = z_center - 0.5 * scale_z
        z_max = z_center + 0.5 * scale_z

        for a, b in zip(starts_map, ends_map):
            all_starts.append(a)
            all_ends.append(b)
            object_names.append(name)
            object_types.append(obj_type)
            object_z_min.append(z_min)
            object_z_max.append(z_max)

    return {
        "seg_starts": np.asarray(all_starts, dtype=np.float64),
        "seg_ends": np.asarray(all_ends, dtype=np.float64),
        "object_names": np.asarray(object_names),
        "object_types": np.asarray(object_types),
        "object_z_min": np.asarray(object_z_min, dtype=np.float64),
        "object_z_max": np.asarray(object_z_max, dtype=np.float64),
    }