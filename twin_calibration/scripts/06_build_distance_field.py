import cv2
import numpy as np
import matplotlib.pyplot as plt

boundary = cv2.imread("output/real_boundary.png", cv2.IMREAD_GRAYSCALE)

# boundary > 0 是障礙物邊界
# distanceTransform 需要非零區域計算到零區域的距離
# 所以我們讓邊界為 0，其他地方為 255
inverse = np.ones_like(boundary, dtype=np.uint8) * 255
inverse[boundary > 0] = 0

dist_px = cv2.distanceTransform(inverse, cv2.DIST_L2, 5)

# resolution = 0.02 m/pixel
dist_m = dist_px * 0.02

np.save("output/real_distance_field_m.npy", dist_m)

plt.figure(figsize=(8, 8))
plt.imshow(dist_m, cmap="jet")
plt.colorbar(label="distance to real boundary [m]")
plt.title("Real map distance field")
plt.axis("equal")
plt.savefig("output/06_real_distance_field.png", dpi=300)
plt.show()