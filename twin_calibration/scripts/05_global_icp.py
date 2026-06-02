import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from common import boundary_to_world_points

def downsample(points, max_points=5000):
    if len(points) <= max_points:
        return points

    idx = np.random.choice(len(points), max_points, replace=False)
    return points[idx]

def best_fit_transform_2d(A, B):
    """
    找 R, t，使 A 對齊 B。
    A, B shape: Nx2
    """
    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_B - R @ centroid_A

    return R, t

def icp_2d(source, target, max_iter=50, tolerance=1e-5):
    """
    source: sim points
    target: real points
    """
    src = source.copy()
    dst = target.copy()

    total_R = np.eye(2)
    total_t = np.zeros(2)

    prev_error = None

    tree = cKDTree(dst)

    for i in range(max_iter):
        distances, indices = tree.query(src, k=1)

        # 移除太遠的錯誤對應點
        max_dist = np.percentile(distances, 80)
        valid = distances < max_dist

        src_valid = src[valid]
        dst_valid = dst[indices[valid]]

        R, t = best_fit_transform_2d(src_valid, dst_valid)

        src = (R @ src.T).T + t

        total_R = R @ total_R
        total_t = R @ total_t + t

        mean_error = np.mean(distances[valid])

        print(f"iter {i:02d}: mean error = {mean_error:.4f} m")

        if prev_error is not None:
            if abs(prev_error - mean_error) < tolerance:
                break

        prev_error = mean_error

    return total_R, total_t, src

real_points = boundary_to_world_points(
    "output/real_boundary.png",
    "data/mapnew.yaml"
)

sim_points = boundary_to_world_points(
    "output/sim_boundary.png",
    "data/sim_map.yaml"
)

real_ds = downsample(real_points, 8000)
sim_ds = downsample(sim_points, 8000)

R, t, sim_aligned = icp_2d(sim_ds, real_ds)

theta = np.arctan2(R[1, 0], R[0, 0])

print("R:")
print(R)
print("t:", t)
print("theta rad:", theta)
print("theta deg:", np.degrees(theta))

np.savez("output/global_transform.npz", R=R, t=t, theta=theta)

plt.figure(figsize=(8, 8))
plt.scatter(real_ds[:, 0], real_ds[:, 1], s=0.3, label="real")
plt.scatter(sim_aligned[:, 0], sim_aligned[:, 1], s=0.3, label="sim aligned")
plt.axis("equal")
plt.legend()
plt.title("After global ICP alignment")
plt.savefig("output/05_global_icp_result.png", dpi=300)
plt.show()