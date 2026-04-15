#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

from .geometry import matrix_from_flat, transform_point


@dataclass
class HandEyeCalibration:
    name: str
    path: str
    T_tool_camera: np.ndarray
    T_camera_tool: np.ndarray
    T_base_board_mean: np.ndarray
    raw: dict


def load_handeye(path: str | Path) -> HandEyeCalibration:
    path = Path(path).resolve()
    with path.open("r") as f:
        raw = yaml.safe_load(f)
    return HandEyeCalibration(
        name=path.stem,
        path=str(path),
        T_tool_camera=matrix_from_flat(raw["T_gripper_cam"]),
        T_camera_tool=matrix_from_flat(raw["T_cam_gripper"]),
        T_base_board_mean=matrix_from_flat(raw["T_base_board_mean"]),
        raw=raw,
    )


def camera_pose_in_base(T_base_tool: np.ndarray, calib: HandEyeCalibration) -> np.ndarray:
    return T_base_tool @ calib.T_tool_camera


def camera_point_to_base(
    T_base_tool: np.ndarray,
    point_camera_m: Iterable[float],
    calib: HandEyeCalibration,
) -> np.ndarray:
    T_base_camera = camera_pose_in_base(T_base_tool, calib)
    return transform_point(T_base_camera, point_camera_m)
