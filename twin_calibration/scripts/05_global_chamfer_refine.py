import numpy as np
import cv2
import yaml
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from common import boundary_to_world_points, load_yaml, world_to_pixel


def transform_points(points, tx, ty, yaw):
    c = np.cos(yaw)
    s = np.sin(yaw)

    R = np.array([
        [c, -s],
        [s,  c]
    ])

    t = np.array([tx, ty])

    return (R @ points.T).T + t


def inverse_transform(tx, ty, yaw):
    """
    已知 real -> twin:
        p_twin = R p_real + t

    回傳 twin -> real:
        p_real = R^T p_twin - R^T t
    """

    c = np.cos(yaw)
    s = np.sin(yaw)

    R = np.array([
        [c, -s],
        [s,  c]
    ])

    t = np.array([tx, ty])

    R_inv = R.T
    t_inv = -R_inv @ t

    yaw_inv = -yaw

    return t_inv[0], t_inv[1], yaw_inv


def sample_distance(points_world, dist_field, map_yaml):
    height, width = dist_field.shape
    resolution = map_yaml["resolution"]
    origin = map_yaml["origin"]

    pix = world_to_pixel(
        points_world,
        height=height,
        resolution=resolution,
        origin=origin
    )

    xs = np.round(pix[:, 0]).astype(int)
    ys = np.round(pix[:, 1]).astype(int)

    valid = (
        (xs >= 0) & (xs < width) &
        (ys >= 0) & (ys < height)
    )

    d = np.ones(len(points_world)) * 5.0
    d[valid] = dist_field[ys[valid], xs[valid]]

    return d


def downsample(points, max_points=12000):
    if len(points) <= max_points:
        return points

    idx = np.random.choice(len(points), max_points, replace=False)
    return points[idx]


# ------------------------------------------------------------
# 讀取 real distance field
# ------------------------------------------------------------

real_yaml = load_yaml("data/mapnew.yaml")
dist_field = np.load("output/real_distance_field_m.npy")

real_points = boundary_to_world_points(
    "output/real_boundary.png",
    "data/mapnew.yaml"
)

twin_points = boundary_to_world_points(
    "output/twin_boundary.png",
    "data/twin_map.yaml"
)

real_points_ds = downsample(real_points, 15000)
twin_points_ds = downsample(twin_points, 12000)


# ------------------------------------------------------------
# 你提供的是 real -> twin transform
# ------------------------------------------------------------

tx_real_to_twin = -8.501021
ty_real_to_twin = 7.580264
yaw_real_to_twin = -1.570832


# ------------------------------------------------------------
# 反轉成 twin -> real transform
# ------------------------------------------------------------

tx0, ty0, yaw0 = inverse_transform(
    tx_real_to_twin,
    ty_real_to_twin,
    yaw_real_to_twin
)

print("Initial twin -> real transform:")
print("tx:", tx0)
print("ty:", ty0)
print("yaw rad:", yaw0)
print("yaw deg:", np.degrees(yaw0))


# ------------------------------------------------------------
# loss function
# ------------------------------------------------------------

def residual_function(params):
    tx, ty, yaw = params

    twin_transformed = transform_points(
        twin_points_ds,
        tx,
        ty,
        yaw
    )

    d = sample_distance(
        twin_transformed,
        dist_field,
        real_yaml
    )

    # 避免遠方錯誤點主導最佳化
    d = np.clip(d, 0.0, 1.0)

    # 加入 prior，避免偏離你原本的轉換太多
    prior_tx = (tx - tx0) / 0.20
    prior_ty = (ty - ty0) / 0.20
    prior_yaw = (yaw - yaw0) / np.deg2rad(2.0)

    residuals = np.concatenate([
        d,
        0.1 * np.array([prior_tx, prior_ty, prior_yaw])
    ])

    return residuals


initial_params = np.array([tx0, ty0, yaw0])

print("Initial mean residual:", np.mean(np.abs(residual_function(initial_params))))


# ------------------------------------------------------------
# 只允許小範圍搜尋
# ------------------------------------------------------------

lower = np.array([
    tx0 - 0.50,
    ty0 - 0.50,
    yaw0 - np.deg2rad(5.0)
])

upper = np.array([
    tx0 + 0.50,
    ty0 + 0.50,
    yaw0 + np.deg2rad(5.0)
])

result = least_squares(
    residual_function,
    initial_params,
    bounds=(lower, upper),
    verbose=2,
    max_nfev=100
)

tx_opt, ty_opt, yaw_opt = result.x

print("\nOptimized twin -> real transform:")
print("tx:", tx_opt)
print("ty:", ty_opt)
print("yaw rad:", yaw_opt)
print("yaw deg:", np.degrees(yaw_opt))
print("Final mean residual:", np.mean(np.abs(residual_function(result.x))))


# ------------------------------------------------------------
# 存成原本後續程式使用的 global_transform.npz
# ------------------------------------------------------------

c = np.cos(yaw_opt)
s = np.sin(yaw_opt)

R = np.array([
    [c, -s],
    [s,  c]
])

t = np.array([tx_opt, ty_opt])

np.savez(
    "output/global_transform.npz",
    R=R,
    t=t,
    theta=yaw_opt,
    tx=tx_opt,
    ty=ty_opt
)

print("Saved: output/global_transform.npz")


# ------------------------------------------------------------
# 視覺化
# ------------------------------------------------------------

twin_initial = transform_points(twin_points_ds, tx0, ty0, yaw0)
twin_opt = transform_points(twin_points_ds, tx_opt, ty_opt, yaw_opt)

plt.figure(figsize=(10, 10))

plt.scatter(
    real_points_ds[:, 0],
    real_points_ds[:, 1],
    s=0.2,
    label="real"
)

plt.scatter(
    twin_initial[:, 0],
    twin_initial[:, 1],
    s=0.3,
    label="twin initial"
)

plt.scatter(
    twin_opt[:, 0],
    twin_opt[:, 1],
    s=0.3,
    label="twin optimized"
)

plt.axis("equal")
plt.legend()
plt.title("Global Chamfer Refinement")
plt.savefig("output/05_global_chamfer_refine_result_twin.png", dpi=300)
plt.show()