import cv2
import numpy as np
import matplotlib.pyplot as plt

def load_binary(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (img > 0).astype(np.uint8)

def extract_boundary(mask):
    """
    用 erosion 找邊界：
    boundary = mask - eroded(mask)
    """
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)
    boundary = mask - eroded
    return boundary

real_occ = load_binary("output/real_occupied.png")
twin_occ = load_binary("output/twin_occupied.png")

real_boundary = extract_boundary(real_occ)
twin_boundary = extract_boundary(twin_occ)

cv2.imwrite("output/real_boundary.png", real_boundary * 255)
cv2.imwrite("output/twin_boundary.png", twin_boundary * 255)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Real boundary")
plt.imshow(real_boundary, cmap="gray")
plt.axis("equal")

plt.subplot(1, 2, 2)
plt.title("Twin boundary")
plt.imshow(twin_boundary, cmap="gray")
plt.axis("equal")

plt.tight_layout()
plt.savefig("output/03_boundaries_twin.png", dpi=200)
plt.show()