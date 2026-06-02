import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_map_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(path)

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

    return img

real_yaml = load_yaml("data/mapnew.yaml")
twin_yaml = load_yaml("data/twin_map.yaml")

real_img = load_map_image("data/mapnew.pgm")
twin_img = load_map_image("data/twin_map.png")

print("real image shape:", real_img.shape)
print("twin image shape:", twin_img.shape)
print("real yaml:", real_yaml)
print("twin yaml:", twin_yaml)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Real LiDAR map")
plt.imshow(real_img, cmap="gray")
plt.axis("equal")

plt.subplot(1, 2, 2)
plt.title("Isaac Sim map")
plt.imshow(twin_img, cmap="gray")
plt.axis("equal")

plt.tight_layout()
plt.savefig("output/01_raw_maps_twin.png", dpi=200)
plt.show()