import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt

def load_map(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(path)

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

    return img

def get_occupied_mask(img, threshold=80):
    """
    黑色或接近黑色視為障礙物。
    threshold 越大，抓到的障礙物越多。
    """
    mask = img < threshold
    return mask.astype(np.uint8)

real_img = load_map("data/mapnew.pgm")
twin_img = load_map("data/twin_map.png")

real_occ = get_occupied_mask(real_img, threshold=80)
twin_occ = get_occupied_mask(twin_img, threshold=80)

cv2.imwrite("output/real_occupied.png", real_occ * 255)
cv2.imwrite("output/twin_occupied.png", twin_occ * 255)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Real occupied mask")
plt.imshow(real_occ, cmap="gray")
plt.axis("equal")

plt.subplot(1, 2, 2)
plt.title("Twin occupied mask")
plt.imshow(twin_occ, cmap="gray")
plt.axis("equal")

plt.tight_layout()
plt.savefig("output/02_occupied_masks_twin.png", dpi=200)
plt.show()