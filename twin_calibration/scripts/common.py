import yaml
import cv2
import numpy as np

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(path)

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

    return img

def pixel_to_world(xs, ys, height, resolution, origin):
    origin_x, origin_y, _ = origin

    xw = origin_x + xs * resolution
    yw = origin_y + (height - ys) * resolution

    return np.stack([xw, yw], axis=1)

def world_to_pixel(points, height, resolution, origin):
    origin_x, origin_y, _ = origin

    xs = (points[:, 0] - origin_x) / resolution
    ys = height - (points[:, 1] - origin_y) / resolution

    return np.stack([xs, ys], axis=1)

def boundary_to_world_points(boundary_path, yaml_path):
    img = load_gray(boundary_path)
    info = load_yaml(yaml_path)

    ys, xs = np.where(img > 0)

    points = pixel_to_world(
        xs=xs,
        ys=ys,
        height=img.shape[0],
        resolution=info["resolution"],
        origin=info["origin"]
    )

    return points