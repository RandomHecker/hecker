import matplotlib.pyplot as plt
from common import boundary_to_world_points

real_points = boundary_to_world_points(
    "output/real_boundary.png",
    "data/mapnew.yaml"
)

twin_points = boundary_to_world_points(
    "output/twin_boundary.png",
    "data/twin_map.yaml"
)

print("real points:", real_points.shape)
print("twin points:", twin_points.shape)

plt.figure(figsize=(8, 8))
plt.scatter(real_points[:, 0], real_points[:, 1], s=0.2, label="real")
plt.scatter(twin_points[:, 0], twin_points[:, 1], s=0.2, label="twin")
plt.axis("equal")
plt.legend()
plt.title("Boundary points in world coordinate")
plt.savefig("output/04_world_points_before_alignment_twin.png", dpi=300)
plt.show()