#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np


def matrix_from_flat(flat: Iterable[float]) -> np.ndarray:
    return np.array(list(flat), dtype=np.float64).reshape(4, 4)


def invert_transform(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def rpy_rad_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy_rad(R: np.ndarray) -> np.ndarray:
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-9
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def make_transform(xyz_m: Iterable[float], rpy_rad: Iterable[float]) -> np.ndarray:
    xyz = np.array(list(xyz_m), dtype=np.float64).reshape(3)
    rpy = np.array(list(rpy_rad), dtype=np.float64).reshape(3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_rad_to_matrix(rpy[0], rpy[1], rpy[2])
    T[:3, 3] = xyz
    return T


def transform_point(T: np.ndarray, point_xyz: Iterable[float]) -> np.ndarray:
    point = np.array(list(point_xyz), dtype=np.float64).reshape(3)
    homo = np.ones(4, dtype=np.float64)
    homo[:3] = point
    return (T @ homo)[:3]


def transform_pose_to_vec_m_rad(T: np.ndarray) -> List[float]:
    xyz = T[:3, 3]
    rpy = matrix_to_rpy_rad(T[:3, :3])
    return xyz.tolist() + rpy.tolist()


def pose_vec_m_rad_to_mm_deg(pose: Iterable[float]) -> List[float]:
    pose = list(pose)
    xyz_mm = [1000.0 * value for value in pose[:3]]
    rpy_deg = [math.degrees(value) for value in pose[3:]]
    return xyz_mm + rpy_deg


def pose_vec_m_rad_to_pretty(pose: Iterable[float]) -> str:
    pose = list(pose)
    xyz = ", ".join(f"{value:.4f}" for value in pose[:3])
    rpy = ", ".join(f"{math.degrees(value):.2f}" for value in pose[3:])
    return f"xyz[m]=({xyz}) rpy[deg]=({rpy})"


def xyz_rpy_deg_to_transform(xyz_m: Iterable[float], rpy_deg: Iterable[float]) -> np.ndarray:
    return make_transform(xyz_m, [math.radians(v) for v in rpy_deg])


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def normalize(vec: Iterable[float]) -> np.ndarray:
    vec = np.array(list(vec), dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        raise ValueError("向量長度過小，無法正規化")
    return vec / norm
