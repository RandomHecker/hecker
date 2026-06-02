import numpy as np


def rectangle_boundary_points(x, y, length, width, theta_deg, step=0.05):
    """
    Generate boundary points of a rotated 2D rectangle.

    Parameters
    ----------
    x, y : float
        Rectangle center in world/sim coordinate.
    length : float
        Rectangle size along local x-axis.
    width : float
        Rectangle size along local y-axis.
    theta_deg : float
        Rotation around z-axis in degrees.
    step : float
        Sampling interval along rectangle boundary, in meters.

    Returns
    -------
    points_world : ndarray, shape (N, 2)
        Boundary points in the same coordinate frame as x, y.
    """

    length = float(length)
    width = float(width)

    if length <= 0 or width <= 0:
        raise ValueError(f"Invalid rectangle size: length={length}, width={width}")

    theta = np.deg2rad(theta_deg)

    half_l = length / 2.0
    half_w = width / 2.0

    corners = np.array([
        [-half_l, -half_w],
        [ half_l, -half_w],
        [ half_l,  half_w],
        [-half_l,  half_w],
    ], dtype=np.float64)

    points = []

    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]

        edge_length = np.linalg.norm(p1 - p0)
        n_samples = max(2, int(np.ceil(edge_length / step)))

        alphas = np.linspace(0.0, 1.0, n_samples)

        for a in alphas:
            p = (1.0 - a) * p0 + a * p1
            points.append(p)

    points = np.array(points, dtype=np.float64)

    c = np.cos(theta)
    s = np.sin(theta)

    R = np.array([
        [c, -s],
        [s,  c],
    ], dtype=np.float64)

    t = np.array([x, y], dtype=np.float64)

    points_world = (R @ points.T).T + t

    return points_world


def apply_transform(points, R, t):
    """
    Apply 2D rigid transform to points.

    Parameters
    ----------
    points : ndarray, shape (N, 2)
        Input 2D points.
    R : ndarray, shape (2, 2)
        Rotation matrix.
    t : ndarray, shape (2,)
        Translation vector.

    Returns
    -------
    transformed : ndarray, shape (N, 2)
        Transformed points.
    """

    points = np.asarray(points, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    return (R @ points.T).T + t