#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyQt/PyVista GUI for marking object/noise seed points.

Version v5 adds Relabel / Erase annotation actions and updated defaults.

Interaction model:
- Mouse buttons are only for 3D camera navigation.
- Press Start picking.
- Move the mouse cursor over a visible point. A small red marker follows the
  nearest selectable point.
- Press keyboard P to confirm that marked point as the seed.
- The colored candidate region is computed from spatial connectivity plus
  weak multi-feature similarity, not color alone.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from scene_semiauto_common import (
    LABELS,
    LABEL_IDS,
    ensure_dir,
    load_npz_xyzrgb,
    load_geometry_prior,
    make_label_colors,
    random_downsample_indices,
    save_npz_xyzrgb,
    save_ply_xyzrgb,
    save_stats_csv,
    write_json,
)

try:
    from PyQt5 import QtWidgets, QtCore
    import pyvista as pv
    from pyvistaqt import QtInteractor
    import vtk
except Exception as exc:  # pragma: no cover
    print("Failed to import PyQt5/pyvista/pyvistaqt/vtk.")
    print("Install with: pip install PyQt5 pyvista pyvistaqt vtk")
    raise exc


USER_LABEL_OPTIONS = [
    ("protected_object", LABEL_IDS["protected_object"]),
    ("dynamic_remove", LABEL_IDS["dynamic_remove"]),
    ("ceiling_remove", LABEL_IDS["ceiling_remove"]),
    ("manual_remove", LABEL_IDS["manual_remove"]),
    ("manual_floor_hint", LABEL_IDS["manual_floor_hint"]),
]

# v6 label-specific defaults.
# Dynamic uses the user's preferred current setting. Protected uses the attached
# setting that worked better for tables/doors. Ceiling/manual keep smaller
# defaults to avoid accidentally selecting too many sparse noise points.
LABEL_DEFAULT_PARAMS = {
    "dynamic_remove": {
        "radius": 2.00,
        "z_band": 2.00,
        "connect_gap": 0.50,
        "seed_color_scale": 75.0,
        "edge_color_scale": 75.0,
        "w_seed_color": 0.18,
        "w_edge_color": 0.18,
        "w_z": 0.15,
        "max_score": 0.75,
        "classifier": "auto",
        "dbscan_eps": 0.48,
        "ensemble_threshold": 0.64,
    },
    "protected_object": {
        "radius": 2.00,
        "z_band": 2.50,
        "connect_gap": 1.00,
        "seed_color_scale": 75.0,
        "edge_color_scale": 75.0,
        "w_seed_color": 0.15,
        "w_edge_color": 0.15,
        "w_z": 0.25,
        "max_score": 0.75,
        "classifier": "svm",
        "dbscan_eps": 0.25,
        "ensemble_threshold": 0.15,
    },
    "ceiling_remove": {
        "radius": 1.20,
        "z_band": 1.20,
        "connect_gap": 0.35,
        "seed_color_scale": 90.0,
        "edge_color_scale": 90.0,
        "w_seed_color": 0.10,
        "w_edge_color": 0.10,
        "w_z": 0.08,
        "max_score": 0.60,
        "classifier": "auto",
        "dbscan_eps": 0.35,
        "ensemble_threshold": 0.45,
    },
    "manual_remove": {
        "radius": 0.80,
        "z_band": 0.80,
        "connect_gap": 0.22,
        "seed_color_scale": 80.0,
        "edge_color_scale": 80.0,
        "w_seed_color": 0.10,
        "w_edge_color": 0.10,
        "w_z": 0.10,
        "max_score": 0.55,
        "classifier": "auto",
        "dbscan_eps": 0.25,
        "ensemble_threshold": 0.50,
    },
    "manual_floor_hint": {
        "radius": 0.60,
        "z_band": 0.35,
        "connect_gap": 0.16,
        "seed_color_scale": 120.0,
        "edge_color_scale": 120.0,
        "w_seed_color": 0.05,
        "w_edge_color": 0.05,
        "w_z": 0.25,
        "max_score": 0.55,
        "classifier": "auto",
        "dbscan_eps": 0.20,
        "ensemble_threshold": 0.55,
    },
}

LABEL_HINTS = {
    "protected_object": "要保留的物件，例如桌子、椅子、門、飲水機。",
    "dynamic_remove": "人員或暫時性物件，後續會從 static scene layer 移除。",
    "ceiling_remove": "少量天花板點雲，後續會移除。",
    "manual_remove": "其他明顯雜訊，後續會移除。",
    "manual_floor_hint": "可選：只有自動地板判斷很差時，才點少量可靠地板提示。",
}

PREVIEW_COLORS = {
    LABEL_IDS["protected_object"]: np.array([255, 100, 0], dtype=np.uint8),
    LABEL_IDS["dynamic_remove"]: np.array([255, 0, 180], dtype=np.uint8),
    LABEL_IDS["ceiling_remove"]: np.array([120, 0, 255], dtype=np.uint8),
    LABEL_IDS["manual_remove"]: np.array([255, 0, 0], dtype=np.uint8),
    LABEL_IDS["manual_floor_hint"]: np.array([0, 180, 255], dtype=np.uint8),
}



# Algorithm is split into 05b_seed_region_algorithm.py.  The filename starts
# with a number to match the thesis/script step naming, so load it with
# importlib instead of a normal Python import.
import importlib.util
_ALGO_PATH = os.path.join(os.path.dirname(__file__), "05b_seed_region_algorithm.py")
_ALGO_SPEC = importlib.util.spec_from_file_location("seed_region_algorithm", _ALGO_PATH)
_ALGO = importlib.util.module_from_spec(_ALGO_SPEC)
assert _ALGO_SPEC is not None and _ALGO_SPEC.loader is not None
sys.modules["seed_region_algorithm"] = _ALGO
_ALGO_SPEC.loader.exec_module(_ALGO)
compute_region_indices = _ALGO.compute_region_indices


class RegionComputeWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(int, bool, object, float, str)
    failed = QtCore.pyqtSignal(int, bool, str)

    def __init__(
        self,
        token: int,
        seed_id: int,
        label_id: int,
        params: dict,
        preview: bool,
        xyz: np.ndarray,
        colors_f32: np.ndarray,
        xy_tree: cKDTree,
        display_idx: Optional[np.ndarray],
        display_xy_tree: Optional[cKDTree],
    ):
        super().__init__()
        self.token = int(token)
        self.seed_id = int(seed_id)
        self.label_id = int(label_id)
        self.params = dict(params)
        self.preview = bool(preview)
        self.xyz = xyz
        self.colors_f32 = colors_f32
        self.xy_tree = xy_tree
        self.display_idx = display_idx
        self.display_xy_tree = display_xy_tree

    @QtCore.pyqtSlot()
    def run(self):
        t0 = time.perf_counter()
        try:
            selected = compute_region_indices(
                seed_id=self.seed_id,
                label_id=self.label_id,
                params=self.params,
                preview=self.preview,
                xyz=self.xyz,
                colors_f32=self.colors_f32,
                xy_tree=self.xy_tree,
                display_idx=self.display_idx,
                display_xy_tree=self.display_xy_tree,
            )
            dt = time.perf_counter() - t0
            mode = "preview" if self.preview else "full-resolution"
            self.finished.emit(self.token, self.preview, selected, dt, mode)
        except Exception as exc:
            self.failed.emit(self.token, self.preview, repr(exc))


class SeedAnnotator(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("Object / Noise Picker")
        self.resize(1640, 1000)

        self.xyz, self.colors, _ = load_npz_xyzrgb(args.scene_npz)
        self.colors = np.asarray(self.colors, dtype=np.uint8)

        if args.color_order == "bgr":
            self.colors = self.colors[:, [2, 1, 0]]
            print("[INFO] Converted input colors from BGR to RGB.")
        elif args.color_order == "rgb":
            print("[INFO] Using input colors as RGB.")
        else:
            raise ValueError(f"Unsupported color_order: {args.color_order}")

        self.colors_f32 = self.colors.astype(np.float32, copy=False)
        self.prior = load_geometry_prior(args.geometry_npz)
        self.n = int(self.xyz.shape[0])
        self.labels = np.zeros(self.n, dtype=np.int16)
        self.seed_records: List[dict] = []
        self.undo_stack: List[dict] = []

        self.display_idx = random_downsample_indices(self.n, args.max_display_points, seed=args.seed)
        self.display_xyz = self.xyz[self.display_idx]
        self.display_colors = self.colors[self.display_idx]
        self.display_tree = cKDTree(self.display_xyz)
        self.display_xy_tree = cKDTree(self.display_xyz[:, :2])
        self.xy_tree = cKDTree(self.xyz[:, :2])

        self.pending_seed_id: Optional[int] = None
        self.pending_label_id: Optional[int] = None
        self.pending_preview_selected: Optional[np.ndarray] = None
        self.pending_params: Optional[dict] = None
        self.compute_token = 0
        self.active_threads: List[QtCore.QThread] = []
        self.active_workers: List[RegionComputeWorker] = []
        self.picking_mode = False
        self.hover_seed_id: Optional[int] = None
        self._last_mouse_xy: Optional[Tuple[int, int]] = None
        self._last_hover_update = 0.0
        self._vtk_observer_ids = []
        self._vtk_interactor = None
        self._vtk_renderer = None
        self._scene_actor = None
        self._reference_actor = None
        self._hover_actor = None
        self._seed_actor = None
        self._region_actor = None
        self._text_actor = None
        self._point_picker = vtk.vtkPointPicker()
        self._point_picker.SetTolerance(float(args.pick_tolerance))

        self.central = QtWidgets.QWidget()
        self.setCentralWidget(self.central)
        layout = QtWidgets.QHBoxLayout(self.central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # Main 3D view.  Give most of the width to the point cloud, but make the
        # right control panel wide enough for large thesis/debugging operation.
        self.plotter = QtInteractor(self.central)
        layout.addWidget(self.plotter.interactor, stretch=7)

        self._apply_large_panel_style()

        panel_scroll = QtWidgets.QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setMinimumWidth(int(getattr(args, "panel_width", 520)))
        panel_scroll.setMaximumWidth(int(getattr(args, "panel_max_width", 720)))
        panel_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(12, 12, 12, 12)
        panel_layout.setSpacing(10)
        panel_scroll.setWidget(panel)
        layout.addWidget(panel_scroll, stretch=2)

        title = QtWidgets.QLabel("Object / noise picker")
        title.setStyleSheet("font-weight: bold; font-size: 24px; padding: 4px;")
        panel_layout.addWidget(title)

        # ------------------------------------------------------------------
        # Collapsible instruction panel.  It starts collapsed so the action
        # buttons get more vertical space.  Check the box in the group title if
        # the instructions are needed again.
        # ------------------------------------------------------------------
        self.instruction_group, instruction_layout = self._make_collapsible_group(
            "Instructions / 操作說明", checked=False
        )
        self.legend = QtWidgets.QLabel(
            "操作方式：\n"
            "1. 選擇目標類型。\n"
            "2. 按 Start picking。\n"
            "3. 移動滑鼠到 3D 點雲上；紅色小點會即時顯示目前將被選到的點。\n"
            "4. 確認紅點位置正確後，按鍵盤 P。\n"
            "5. 系統會自動找出候選點群；合理就按 Accept，不合理就 Reject 後重選。\n\n"
            "紅點只是視覺標記，實際 seed 是單一點雲點；紅點大小不代表物件大小或選取範圍。\n"
            "滑鼠左鍵/右鍵只用來旋轉、平移、縮放視角，不用來選點。"
        )
        self.legend.setWordWrap(True)
        self.legend.setStyleSheet(
            "background-color: #f5f5f5; padding: 10px; border: 1px solid #bdbdbd;"
        )
        instruction_layout.addWidget(self.legend)
        panel_layout.addWidget(self.instruction_group)
        self._toggle_group_children(self.instruction_group, False)

        # ------------------------------------------------------------------
        # Target / action panel.
        # ------------------------------------------------------------------
        self.target_group, target_layout = self._make_collapsible_group(
            "Target and action / 標註種類", checked=True
        )

        target_layout.addWidget(QtWidgets.QLabel("Target type"))
        self.label_combo = QtWidgets.QComboBox()
        for name, lab in USER_LABEL_OPTIONS:
            self.label_combo.addItem(f"{name}", lab)
        self.label_combo.currentIndexChanged.connect(self.update_label_hint)
        target_layout.addWidget(self.label_combo)

        self.label_hint = QtWidgets.QLabel("")
        self.label_hint.setWordWrap(True)
        self.label_hint.setStyleSheet("color: #444444; padding: 4px;")
        target_layout.addWidget(self.label_hint)

        target_layout.addWidget(QtWidgets.QLabel("Accept action"))
        self.action_combo = QtWidgets.QComboBox()
        self.action_combo.addItem("Add only to unlabeled points", "add_unlabeled")
        self.action_combo.addItem("Relabel / overwrite selected region", "overwrite")
        self.action_combo.addItem("Erase annotation in selected region", "erase")
        target_layout.addWidget(self.action_combo)

        self.action_hint = QtWidgets.QLabel(
            "Use Add for normal labeling. Use Relabel if the region was previously labeled incorrectly. "
            "Use Erase to clear a wrong annotation back to unlabeled."
        )
        self.action_hint.setWordWrap(True)
        self.action_hint.setStyleSheet("color: #555555; padding: 4px;")
        target_layout.addWidget(self.action_hint)
        panel_layout.addWidget(self.target_group)

        # Status is always visible because it tells the user what to do next.
        self.status_label = QtWidgets.QLabel("Status: ready")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(58)
        self.status_label.setStyleSheet(
            "background-color: #fff4cc; padding: 10px; border: 1px solid #d0b000; "
            "font-weight: bold; font-size: 17px;"
        )
        panel_layout.addWidget(self.status_label)

        # ------------------------------------------------------------------
        # Region search / parameter panel.
        # ------------------------------------------------------------------
        self.search_group, search_layout = self._make_collapsible_group(
            "Region search / 搜尋範圍", checked=True
        )

        search_layout.addWidget(QtWidgets.QLabel("Search distance (m)"))
        self.radius_box = QtWidgets.QDoubleSpinBox()
        self.radius_box.setDecimals(2)
        self.radius_box.setRange(0.05, 12.0)
        self.radius_box.setSingleStep(0.05)
        self.radius_box.setValue(args.default_region_radius)
        self.radius_box.valueChanged.connect(self._on_basic_distance_changed)
        search_layout.addWidget(self.radius_box)

        self.advanced_group = QtWidgets.QGroupBox("Advanced parameters / 進階參數")
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)
        adv = QtWidgets.QFormLayout(self.advanced_group)
        adv.setLabelAlignment(QtCore.Qt.AlignLeft)
        adv.setFormAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        adv.setHorizontalSpacing(10)
        adv.setVerticalSpacing(8)

        self.z_box = QtWidgets.QDoubleSpinBox()
        self.z_box.setDecimals(2)
        self.z_box.setRange(0.02, 12.0)
        self.z_box.setSingleStep(0.05)
        self.z_box.setValue(args.default_z_band)
        adv.addRow("Z band from seed (m)", self.z_box)

        self.connect_gap_box = QtWidgets.QDoubleSpinBox()
        self.connect_gap_box.setDecimals(2)
        self.connect_gap_box.setRange(0.03, 1.00)
        self.connect_gap_box.setSingleStep(0.01)
        self.connect_gap_box.setValue(args.default_connect_gap)
        adv.addRow("Connectivity gap (m)", self.connect_gap_box)

        self.seed_color_scale_box = QtWidgets.QDoubleSpinBox()
        self.seed_color_scale_box.setDecimals(1)
        self.seed_color_scale_box.setRange(1.0, 500.0)
        self.seed_color_scale_box.setSingleStep(5.0)
        self.seed_color_scale_box.setValue(args.seed_color_scale)
        adv.addRow("Seed color scale", self.seed_color_scale_box)

        self.edge_color_scale_box = QtWidgets.QDoubleSpinBox()
        self.edge_color_scale_box.setDecimals(1)
        self.edge_color_scale_box.setRange(1.0, 500.0)
        self.edge_color_scale_box.setSingleStep(5.0)
        self.edge_color_scale_box.setValue(args.edge_color_scale)
        adv.addRow("Neighbor color scale", self.edge_color_scale_box)

        self.w_seed_color_box = QtWidgets.QDoubleSpinBox()
        self.w_seed_color_box.setDecimals(2)
        self.w_seed_color_box.setRange(0.0, 10.0)
        self.w_seed_color_box.setSingleStep(0.05)
        self.w_seed_color_box.setValue(args.w_seed_color)
        adv.addRow("Seed color weight", self.w_seed_color_box)

        self.w_edge_color_box = QtWidgets.QDoubleSpinBox()
        self.w_edge_color_box.setDecimals(2)
        self.w_edge_color_box.setRange(0.0, 10.0)
        self.w_edge_color_box.setSingleStep(0.05)
        self.w_edge_color_box.setValue(args.w_edge_color)
        adv.addRow("Neighbor color weight", self.w_edge_color_box)

        self.w_z_box = QtWidgets.QDoubleSpinBox()
        self.w_z_box.setDecimals(2)
        self.w_z_box.setRange(0.0, 10.0)
        self.w_z_box.setSingleStep(0.05)
        self.w_z_box.setValue(args.w_z)
        adv.addRow("Height continuity weight", self.w_z_box)

        self.max_score_box = QtWidgets.QDoubleSpinBox()
        self.max_score_box.setDecimals(2)
        self.max_score_box.setRange(0.2, 20.0)
        self.max_score_box.setSingleStep(0.1)
        self.max_score_box.setValue(args.max_score)
        adv.addRow("Growth threshold", self.max_score_box)

        self.classifier_combo = QtWidgets.QComboBox()
        self.classifier_combo.addItem("auto")
        self.classifier_combo.addItem("rf")
        self.classifier_combo.addItem("lda")
        self.classifier_combo.addItem("svm")
        self.classifier_combo.addItem("none")
        adv.addRow("Local classifier", self.classifier_combo)

        self.dbscan_eps_box = QtWidgets.QDoubleSpinBox()
        self.dbscan_eps_box.setDecimals(2)
        self.dbscan_eps_box.setRange(0.10, 3.00)
        self.dbscan_eps_box.setSingleStep(0.05)
        self.dbscan_eps_box.setValue(args.dbscan_eps)
        adv.addRow("DBSCAN eps", self.dbscan_eps_box)

        self.ensemble_threshold_box = QtWidgets.QDoubleSpinBox()
        self.ensemble_threshold_box.setDecimals(2)
        self.ensemble_threshold_box.setRange(0.05, 0.95)
        self.ensemble_threshold_box.setSingleStep(0.02)
        self.ensemble_threshold_box.setValue(args.ensemble_threshold)
        adv.addRow("Ensemble threshold", self.ensemble_threshold_box)

        self.only_unlabeled_checkbox = QtWidgets.QCheckBox("Legacy: only assign unlabeled points")
        self.only_unlabeled_checkbox.setChecked(True)
        self.only_unlabeled_checkbox.setVisible(False)

        self.recompute_button = QtWidgets.QPushButton("Recompute preview")
        self.recompute_button.clicked.connect(self.recompute_preview)
        adv.addRow(self.recompute_button)

        search_layout.addWidget(self.advanced_group)
        panel_layout.addWidget(self.search_group)
        self.advanced_group.toggled.connect(self._toggle_advanced_group)
        self._toggle_advanced_group(False)

        # ------------------------------------------------------------------
        # Large action button panel.
        # ------------------------------------------------------------------
        self.button_group, button_layout = self._make_collapsible_group(
            "Main actions / 主要操作按鈕", checked=True
        )

        self.pick_button = QtWidgets.QPushButton("Start picking")
        self.pick_button.clicked.connect(self.toggle_picking_mode)
        button_layout.addWidget(self.pick_button)

        self.accept_button = QtWidgets.QPushButton("Accept region")
        self.accept_button.clicked.connect(self.accept_preview)
        button_layout.addWidget(self.accept_button)

        self.reject_button = QtWidgets.QPushButton("Reject region")
        self.reject_button.clicked.connect(self.reject_preview)
        button_layout.addWidget(self.reject_button)

        self.undo_button = QtWidgets.QPushButton("Undo last accepted")
        self.undo_button.clicked.connect(self.undo_last_seed)
        button_layout.addWidget(self.undo_button)

        self.save_button = QtWidgets.QPushButton("Save annotations")
        self.save_button.clicked.connect(self.save_outputs)
        button_layout.addWidget(self.save_button)

        self.view_button = QtWidgets.QPushButton("Toggle label view")
        self.view_button.clicked.connect(self.toggle_view)
        button_layout.addWidget(self.view_button)
        self.showing_labels = False

        panel_layout.addWidget(self.button_group)

        # ------------------------------------------------------------------
        # Collapsible log panel.  It can be closed to give more vertical space
        # to the action buttons, but remains available when debugging is needed.
        # ------------------------------------------------------------------
        self.log_group, log_layout = self._make_collapsible_group(
            "Log / 訊息紀錄", checked=False
        )
        self.info = QtWidgets.QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMinimumHeight(180)
        log_layout.addWidget(self.info)
        panel_layout.addWidget(self.log_group)
        self._toggle_group_children(self.log_group, False)

        panel_layout.addStretch()

        self.update_label_hint()
        self._add_scene_rgb()
        self.plotter.add_axes()
        self.plotter.show_grid()
        self._install_key_picking_observers()
        self.log(f"Loaded scene: {self.n} points, displaying {len(self.display_idx)} points.")
        self.log("How to pick: Start picking -> move cursor until the red marker snaps to the desired point -> press P.")


    def _apply_large_panel_style(self) -> None:
        """Apply a larger, easier-to-read style to the right control panel."""
        button_font = int(getattr(self.args, "button_font_size", 18))
        control_font = int(getattr(self.args, "control_font_size", 16))
        button_height = int(getattr(self.args, "button_height", 48))
        self.setStyleSheet(f"""
            QWidget {{
                font-size: {control_font}px;
            }}
            QGroupBox {{
                font-size: {control_font + 1}px;
                font-weight: bold;
                border: 1px solid #bdbdbd;
                border-radius: 6px;
                margin-top: 14px;
                padding-top: 10px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }}
            QGroupBox::indicator {{
                width: 22px;
                height: 22px;
            }}
            QLabel {{
                font-size: {control_font}px;
            }}
            QPushButton {{
                font-size: {button_font}px;
                font-weight: bold;
                min-height: {button_height}px;
                padding: 8px 12px;
            }}
            QComboBox, QDoubleSpinBox {{
                font-size: {control_font}px;
                min-height: 38px;
                padding: 4px;
            }}
            QTextEdit {{
                font-size: {max(13, control_font - 1)}px;
            }}
            QScrollArea {{
                border: none;
            }}
        """)

    def _make_collapsible_group(self, title: str, checked: bool = True):
        """Create a checkable group box whose contents can be collapsed."""
        group = QtWidgets.QGroupBox(title)
        group.setCheckable(True)
        group.setChecked(bool(checked))
        layout = QtWidgets.QVBoxLayout(group)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        group.toggled.connect(lambda state, g=group: self._toggle_group_children(g, state))
        return group, layout

    def _toggle_group_children(self, group: QtWidgets.QGroupBox, checked: bool) -> None:
        """Hide/show all direct child widgets/layout contents while keeping group title visible."""
        lay = group.layout()
        if lay is None:
            return
        for i in range(lay.count()):
            item = lay.itemAt(i)
            if item is None:
                continue
            w = item.widget()
            if w is not None:
                w.setVisible(bool(checked))
            child_lay = item.layout()
            if child_lay is not None:
                for j in range(child_lay.count()):
                    cw = child_lay.itemAt(j).widget()
                    if cw is not None:
                        cw.setVisible(bool(checked))

    def _toggle_advanced_group(self, checked: bool) -> None:
        # Keep the group title visible but hide all advanced controls until the
        # user explicitly opens them.  The side panel is inside a scroll area,
        # so opening this section will not break the window layout.
        lay = self.advanced_group.layout()
        if lay is None:
            return
        for i in range(lay.count()):
            item = lay.itemAt(i)
            if item is None:
                continue
            w = item.widget()
            if w is not None:
                w.setVisible(bool(checked))
            child_lay = item.layout()
            if child_lay is not None:
                for j in range(child_lay.count()):
                    cw = child_lay.itemAt(j).widget()
                    if cw is not None:
                        cw.setVisible(bool(checked))

    def log(self, msg: str) -> None:
        self.info.append(str(msg))

    def _set_classifier_combo(self, name: str) -> None:
        idx = self.classifier_combo.findText(str(name))
        if idx >= 0:
            self.classifier_combo.setCurrentIndex(idx)

    def _apply_label_defaults(self, name: str) -> None:
        cfg = LABEL_DEFAULT_PARAMS.get(str(name))
        if not cfg:
            return
        # Switching target type should switch to a sensible starting point for
        # that type.  Users can still open Advanced parameters and tune after.
        self.radius_box.blockSignals(True)
        self.radius_box.setValue(float(cfg["radius"]))
        self.radius_box.blockSignals(False)
        self.z_box.setValue(float(cfg["z_band"]))
        self.connect_gap_box.setValue(float(cfg["connect_gap"]))
        self.seed_color_scale_box.setValue(float(cfg["seed_color_scale"]))
        self.edge_color_scale_box.setValue(float(cfg["edge_color_scale"]))
        self.w_seed_color_box.setValue(float(cfg["w_seed_color"]))
        self.w_edge_color_box.setValue(float(cfg["w_edge_color"]))
        self.w_z_box.setValue(float(cfg["w_z"]))
        self.max_score_box.setValue(float(cfg["max_score"]))
        self.dbscan_eps_box.setValue(float(cfg["dbscan_eps"]))
        self.ensemble_threshold_box.setValue(float(cfg["ensemble_threshold"]))
        self._set_classifier_combo(str(cfg["classifier"]))

    def update_label_hint(self) -> None:
        lab = int(self.label_combo.currentData())
        name = LABELS.get(lab, "unknown")
        self.label_hint.setText(LABEL_HINTS.get(name, ""))
        self._apply_label_defaults(name)
        self.log(f"Target type changed to {name}; loaded label-specific defaults.")

    def _on_basic_distance_changed(self) -> None:
        if not self.advanced_group.isChecked():
            r = float(self.radius_box.value())
            self.z_box.setValue(max(0.20, min(3.0, r)))
            self.connect_gap_box.setValue(max(0.08, min(0.50, r * 0.25)))

    def _current_params(self) -> dict:
        r = float(self.radius_box.value())
        z_band = float(self.z_box.value()) if self.advanced_group.isChecked() else max(0.50, min(2.00, r))
        connect_gap = float(self.connect_gap_box.value()) if self.advanced_group.isChecked() else max(0.08, min(0.50, r * 0.25))
        return {
            "radius": r,
            "z_band": z_band,
            "connect_gap": connect_gap,
            "seed_color_scale": float(self.seed_color_scale_box.value()),
            "edge_color_scale": float(self.edge_color_scale_box.value()),
            "z_scale": max(0.08, z_band * 0.35),
            "w_seed_color": float(self.w_seed_color_box.value()),
            "w_edge_color": float(self.w_edge_color_box.value()),
            "w_z": float(self.w_z_box.value()),
            "max_score": float(self.max_score_box.value()),
            "classifier_method": str(self.classifier_combo.currentText()),
            "dbscan_eps": float(self.dbscan_eps_box.value()),
            "dbscan_min_samples": int(self.args.dbscan_min_samples),
            "ensemble_threshold": float(self.ensemble_threshold_box.value()),
            "w_graph": float(self.args.w_graph),
            "w_dbscan": float(self.args.w_dbscan),
            "w_classifier": float(self.args.w_classifier),
            "w_color": float(self.args.w_color),
            "w_height": float(self.args.w_height),
            "max_component_points": int(self.args.max_component_points),
        }

    def _make_display_polydata(self, colors: np.ndarray) -> pv.PolyData:
        cloud = pv.PolyData(self.display_xyz)
        cloud["rgb"] = colors.astype(np.uint8)
        return cloud

    def _remove_actor(self, actor_ref_name: str) -> None:
        actor = getattr(self, actor_ref_name, None)
        if actor is not None:
            try:
                self.plotter.remove_actor(actor)
            except Exception:
                pass
            setattr(self, actor_ref_name, None)

    def _set_status(self, text: str, busy: bool = False) -> None:
        self.status_label.setText("Status: " + text)
        if busy:
            self.status_label.setStyleSheet("background-color: #ffe2b8; padding: 8px; border: 1px solid #d97706; font-weight: bold;")
        else:
            self.status_label.setStyleSheet("background-color: #fff4cc; padding: 8px; border: 1px solid #d0b000; font-weight: bold;")

    def _add_scene_rgb(self) -> None:
        self.plotter.clear()
        self._scene_actor = None
        self._reference_actor = None
        self._hover_actor = None
        self._seed_actor = None
        self._region_actor = None
        self._text_actor = None
        cloud = self._make_display_polydata(self.display_colors)
        self._scene_actor = self.plotter.add_points(
            cloud,
            scalars="rgb",
            rgb=True,
            point_size=self.args.point_size,
            render_points_as_spheres=False,
            name="scene_rgb",
        )
        self._add_reference_boundary()
        self._add_pending_preview_actor()
        self._add_hover_actor()
        self.plotter.add_axes()
        self.plotter.show_grid()

    def _add_reference_boundary(self) -> None:
        b = self.prior["boundary_xy"]
        if b.shape[0] > self.args.max_boundary_points:
            idx = random_downsample_indices(b.shape[0], self.args.max_boundary_points, seed=12)
            b = b[idx]
        z = np.full((b.shape[0], 1), self.args.reference_z)
        pts = np.hstack([b[:, :2], z])
        cloud = pv.PolyData(pts)
        cloud["rgb"] = np.tile(np.array([[0, 0, 0]], dtype=np.uint8), (pts.shape[0], 1))
        self._reference_actor = self.plotter.add_points(
            cloud,
            scalars="rgb",
            rgb=True,
            point_size=max(self.args.point_size + 1, 4),
            render_points_as_spheres=False,
            name="reference_boundary",
        )

    def _show_overlay_text(self, message: str, color: str = "red") -> None:
        self._remove_actor("_text_actor")
        try:
            self._text_actor = self.plotter.add_text(message, position="upper_left", font_size=12, color=color)
        except Exception:
            self._text_actor = None
        try:
            self.plotter.render()
        except Exception:
            pass

    def _hide_overlay_text(self) -> None:
        self._remove_actor("_text_actor")

    def _camera_state(self):
        try:
            return self.plotter.camera_position
        except Exception:
            return None

    def _restore_camera_state(self, state) -> None:
        if state is None:
            return
        try:
            self.plotter.camera_position = state
        except Exception:
            pass

    def _add_marker_actor(self, actor_name: str, point_id: Optional[int], color: Tuple[int, int, int], point_size: int) -> None:
        # Keep camera fixed.  Adding/removing a tiny hover actor must not reset
        # zoom or view direction, otherwise the marker appears and the camera
        # jumps back, which makes picking unusable.
        cam = self._camera_state()
        self._remove_actor(actor_name)
        if point_id is None:
            self._restore_camera_state(cam)
            return
        pt = self.xyz[[int(point_id)]]
        cloud = pv.PolyData(pt)
        cloud["rgb"] = np.array([list(color)], dtype=np.uint8)
        try:
            actor = self.plotter.add_points(
                cloud,
                scalars="rgb",
                rgb=True,
                point_size=int(point_size),
                render_points_as_spheres=True,
                reset_camera=False,
            )
        except TypeError:
            actor = self.plotter.add_points(
                cloud,
                scalars="rgb",
                rgb=True,
                point_size=int(point_size),
                render_points_as_spheres=True,
            )
        setattr(self, actor_name, actor)
        self._restore_camera_state(cam)
        try:
            self.plotter.render()
        except Exception:
            pass

    def _add_hover_actor(self) -> None:
        self._add_marker_actor("_hover_actor", self.hover_seed_id, (255, 0, 0), self.args.hover_point_size)

    def _add_seed_actor_only(self) -> None:
        self._add_marker_actor("_seed_actor", self.pending_seed_id, (255, 0, 0), self.args.seed_point_size)

    def _add_pending_preview_actor(self) -> None:
        cam = self._camera_state()
        self._remove_actor("_region_actor")
        selected = self.pending_preview_selected
        if selected is not None and selected.size > 0:
            # Draw only points that are also in the displayed cloud.  This makes
            # the RGB preview and later label view visually consistent, while
            # the stored annotation still uses the full-resolution selected set.
            sel_mask = np.zeros(self.n, dtype=bool)
            sel_mask[np.asarray(selected, dtype=np.int64)] = True
            draw_ids = self.display_idx[sel_mask[self.display_idx]]
            if draw_ids.size == 0:
                draw_ids = np.asarray(selected, dtype=np.int64)
            if draw_ids.size > self.args.max_preview_points:
                rng = np.random.default_rng(99)
                draw_ids = rng.choice(draw_ids, size=self.args.max_preview_points, replace=False)
            pts = self.xyz[draw_ids]
            lab = int(self.pending_label_id) if self.pending_label_id is not None else 0
            color = PREVIEW_COLORS.get(lab, np.array([255, 0, 0], dtype=np.uint8))
            cloud = pv.PolyData(pts)
            cloud["rgb"] = np.tile(color[None, :], (pts.shape[0], 1))
            try:
                self._region_actor = self.plotter.add_points(
                    cloud,
                    scalars="rgb",
                    rgb=True,
                    point_size=max(self.args.point_size + 2, 5),
                    render_points_as_spheres=False,
                    reset_camera=False,
                )
            except TypeError:
                self._region_actor = self.plotter.add_points(
                    cloud,
                    scalars="rgb",
                    rgb=True,
                    point_size=max(self.args.point_size + 2, 5),
                    render_points_as_spheres=False,
                )
        self._add_seed_actor_only()
        self._restore_camera_state(cam)

    def toggle_view(self) -> None:
        self.showing_labels = not self.showing_labels
        if self.showing_labels:
            self.show_labels()
        else:
            self.show_rgb()

    def show_rgb(self) -> None:
        self.showing_labels = False
        self._add_scene_rgb()
        self.log("Showing RGB view.")

    def show_labels(self) -> None:
        self.showing_labels = True
        disp_labels = self.labels[self.display_idx]
        label_colors = make_label_colors(disp_labels)
        self.plotter.clear()
        self._scene_actor = None
        self._reference_actor = None
        self._hover_actor = None
        self._seed_actor = None
        self._region_actor = None
        self._text_actor = None
        cloud = self._make_display_polydata(label_colors)
        self._scene_actor = self.plotter.add_points(
            cloud,
            scalars="rgb",
            rgb=True,
            point_size=self.args.point_size + 1,
            render_points_as_spheres=False,
            name="label_view",
        )
        self._add_reference_boundary()
        self._add_pending_preview_actor()
        self._add_hover_actor()
        self.plotter.add_axes()
        self.plotter.show_grid()
        self.log("Showing label view. Gray means unlabeled; colored overlay is current preview.")

    def _get_interactor(self):
        candidates = []
        iren = getattr(self.plotter, "iren", None)
        if iren is not None and hasattr(iren, "interactor"):
            candidates.append(iren.interactor)
        if hasattr(self.plotter, "interactor"):
            candidates.append(self.plotter.interactor)
        if iren is not None:
            candidates.append(iren)
        for c in candidates:
            if c is not None and hasattr(c, "AddObserver") and hasattr(c, "GetEventPosition"):
                return c
        return None

    def _get_renderer(self):
        r = getattr(self.plotter, "renderer", None)
        for attr in ("GetVTKObject", "renderer", "_renderer"):
            try:
                obj = getattr(r, attr)
                if callable(obj):
                    obj = obj()
                if obj is not None and hasattr(obj, "GetActors"):
                    return obj
            except Exception:
                pass
        return r

    def _install_key_picking_observers(self) -> None:
        self._vtk_interactor = self._get_interactor()
        self._vtk_renderer = self._get_renderer()
        if self._vtk_interactor is None:
            self.log("Picking backend warning: cannot access VTK interactor. P-key picking may not work.")
            return
        try:
            self._vtk_observer_ids.append((self._vtk_interactor, self._vtk_interactor.AddObserver("MouseMoveEvent", self._on_vtk_mouse_move, 1.0)))
            self._vtk_observer_ids.append((self._vtk_interactor, self._vtk_interactor.AddObserver("KeyPressEvent", self._on_vtk_key_press, 1.0)))
            self.log("Picking backend ready.")
        except Exception as exc:
            self.log(f"Picking backend warning: failed to install observer: {repr(exc)}")

    def toggle_picking_mode(self) -> None:
        self.picking_mode = not self.picking_mode
        if self.picking_mode:
            self.pick_button.setText("Stop picking")
            self._set_status("Picking ON. Move cursor until the red marker snaps to the target point, then press P.", busy=False)
            self._show_overlay_text("Picking ON: hover point, press P", color="red")
            self.log("Picking ON: move cursor onto a visible point. Red marker shows the current selectable point. Press P to confirm.")
        else:
            self.pick_button.setText("Start picking")
            self.hover_seed_id = None
            self._remove_actor("_hover_actor")
            self._hide_overlay_text()
            self._set_status("Picking OFF. Camera navigation only.", busy=False)
            self.log("Picking OFF.")

    def _on_vtk_mouse_move(self, obj, event) -> None:
        try:
            self._last_mouse_xy = tuple(int(v) for v in obj.GetEventPosition())
        except Exception:
            return
        if not self.picking_mode:
            return
        now = time.perf_counter()
        if now - self._last_hover_update < float(self.args.hover_update_sec):
            return
        self._last_hover_update = now
        seed_id, reason = self._pick_display_point_from_screen(obj, quiet=True)
        if seed_id is not None and seed_id != self.hover_seed_id:
            self.hover_seed_id = int(seed_id)
            self._add_hover_actor()
            self._set_status("Hover point ready. Press P to confirm this red point.", busy=False)
        elif seed_id is None and self.hover_seed_id is not None:
            self.hover_seed_id = None
            self._remove_actor("_hover_actor")
            self._set_status("Move cursor closer to a visible point; red marker will appear when selectable.", busy=False)

    def _on_vtk_key_press(self, obj, event) -> None:
        try:
            key = str(obj.GetKeySym()).lower()
        except Exception:
            key = ""
        if key != "p":
            return
        if not self.picking_mode:
            self._set_status("Press Start picking first.", busy=False)
            self.log("P pressed while picking is OFF.")
            return
        if self.hover_seed_id is None:
            seed_id, reason = self._pick_display_point_from_screen(obj, quiet=False)
            if seed_id is None:
                self._set_status("No selectable point under cursor. Move cursor until a red marker appears, then press P.", busy=False)
                self.log("Pick failed: " + reason)
                return
            self.hover_seed_id = int(seed_id)
            self._add_hover_actor()
        self.log(f"P confirmed seed point index={int(self.hover_seed_id)}.")
        self.on_pick(int(self.hover_seed_id))

    def _pick_display_point_from_screen(self, obj, quiet: bool = True) -> Tuple[Optional[int], str]:
        try:
            x, y = obj.GetEventPosition()
            x, y = int(x), int(y)
            self._last_mouse_xy = (x, y)
        except Exception:
            if self._last_mouse_xy is None:
                return None, "cannot read cursor position"
            x, y = self._last_mouse_xy

        renderer = self._vtk_renderer or self._get_renderer()
        if renderer is None:
            return None, "no renderer"

        try:
            ok = bool(self._point_picker.Pick(float(x), float(y), 0.0, renderer))
            if ok:
                pid = int(self._point_picker.GetPointId())
                actor = self._point_picker.GetActor()
                if 0 <= pid < len(self.display_idx) and (actor is None or actor == self._scene_actor):
                    return int(self.display_idx[pid]), "picked scene point"
                # If actor comparison fails in this VTK/PyVista version, use the
                # picked world position but still snap to the nearest displayed
                # cloud point with a strict distance gate.
                picked_world = np.asarray(self._point_picker.GetPickPosition(), dtype=np.float64)
                if picked_world.shape == (3,) and np.all(np.isfinite(picked_world)):
                    dist, disp_id = self.display_tree.query(picked_world, k=1)
                    if np.isfinite(dist) and float(dist) <= float(self.args.max_hover_distance):
                        return int(self.display_idx[int(disp_id)]), f"snapped from picked position, dist={float(dist):.3f}"
        except Exception as exc:
            if not quiet:
                self.log(f"VTK point picker failed: {repr(exc)}")

        return None, "cursor is not close enough to a visible point"

    def on_pick(self, orig_id: int) -> None:
        self.pending_seed_id = int(orig_id)
        self.pending_label_id = int(self.label_combo.currentData())
        self.pending_params = self._current_params()
        self.pending_preview_selected = None
        name = LABELS.get(int(self.pending_label_id), "unknown")

        self._remove_actor("_hover_actor")
        self._remove_actor("_region_actor")
        self._add_seed_actor_only()
        self._set_status(f"Seed confirmed for {name}. Computing region...", busy=True)
        self._show_overlay_text("Seed confirmed. Computing region...", color="red")
        self.log(f"Seed confirmed: index={orig_id}, label={name}. Red marker is visual only; actual seed is one point.")
        QtWidgets.QApplication.processEvents()
        self._start_region_compute(preview=True)

    def _set_controls_enabled_during_compute(self, enabled: bool) -> None:
        self.pick_button.setEnabled(True)
        self.accept_button.setEnabled(enabled)
        self.reject_button.setEnabled(enabled)
        self.undo_button.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
        self.view_button.setEnabled(enabled)
        self.recompute_button.setEnabled(enabled)

    def _start_region_compute(self, preview: bool) -> None:
        if self.pending_seed_id is None or self.pending_label_id is None:
            return
        self.compute_token += 1
        token = int(self.compute_token)
        params = self._current_params() if preview else (self.pending_params or self._current_params())
        if preview:
            self.pending_params = params
        mode = "preview" if preview else "full-resolution accept"
        self._set_controls_enabled_during_compute(False)
        self._set_status(f"Computing {mode}...", busy=True)
        self._show_overlay_text(f"Computing {mode}...", color="red")

        thread = QtCore.QThread(self)
        worker = RegionComputeWorker(
            token=token,
            seed_id=int(self.pending_seed_id),
            label_id=int(self.pending_label_id),
            params=params,
            preview=preview,
            xyz=self.xyz,
            colors_f32=self.colors_f32,
            xy_tree=self.xy_tree,
            display_idx=self.display_idx,
            display_xy_tree=self.display_xy_tree,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_region_compute_finished)
        worker.failed.connect(self._on_region_compute_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda t=thread, w=worker: self._cleanup_thread(t, w))
        self.active_threads.append(thread)
        self.active_workers.append(worker)
        thread.start()

    def _cleanup_thread(self, thread, worker) -> None:
        if thread in self.active_threads:
            self.active_threads.remove(thread)
        if worker in self.active_workers:
            self.active_workers.remove(worker)

    @QtCore.pyqtSlot(int, bool, object, float, str)
    def _on_region_compute_finished(self, token: int, preview: bool, selected_obj, elapsed: float, mode: str) -> None:
        if int(token) != int(self.compute_token):
            self.log(f"Ignored stale {mode} result from older seed.")
            return
        selected = np.asarray(selected_obj, dtype=np.int64)
        self._set_controls_enabled_during_compute(True)
        try:
            dbg = getattr(_ALGO, "LAST_DEBUG", None)
            if dbg is not None:
                self.log(
                    "Algorithm debug: "
                    f"candidate={getattr(dbg, 'candidate_count', -1)}, "
                    f"selected={getattr(dbg, 'selected_count', -1)}, "
                    f"graph={getattr(dbg, 'graph_count', -1)}, "
                    f"dbscan={getattr(dbg, 'dbscan_count', -1)}, "
                    f"classifier={getattr(dbg, 'classifier_used', 'none')}, "
                    f"classifier_points={getattr(dbg, 'classifier_count', -1)}, "
                    f"floor_blocked={getattr(dbg, 'floor_blocked_count', -1)}, "
                    f"method={getattr(dbg, 'graph_method', 'unknown')}, "
                    f"effective_gap={getattr(dbg, 'effective_gap', -1):.3f}, "
                    f"dbscan_limited={getattr(dbg, 'dbscan_limited', -1)}"
                )
        except Exception:
            pass
        if preview:
            self.pending_preview_selected = selected
            self._add_pending_preview_actor()
            self._hide_overlay_text()
            self._set_status(f"Region ready: {selected.size} points, {elapsed:.2f}s. Inspect, then Accept or Reject.", busy=False)
            self.log(f"Region ready: full-resolution candidate={selected.size} points, time={elapsed:.3f}s. Preview displays the same region on visible/displayed points.")
        else:
            self._hide_overlay_text()
            self._apply_full_resolution_selection(selected, elapsed)

    @QtCore.pyqtSlot(int, bool, str)
    def _on_region_compute_failed(self, token: int, preview: bool, error: str) -> None:
        if int(token) != int(self.compute_token):
            return
        self._set_controls_enabled_during_compute(True)
        self._hide_overlay_text()
        self._set_status("Computation failed. See log.", busy=False)
        self.log(f"Region computation failed: {error}")

    def recompute_preview(self) -> None:
        if self.pending_seed_id is None or self.pending_label_id is None:
            self.log("No pending seed. Pick a seed first.")
            return
        self._remove_actor("_region_actor")
        self._add_seed_actor_only()
        self.log("Recomputing region with current advanced parameters...")
        self._start_region_compute(preview=True)

    def accept_preview(self) -> None:
        if self.pending_preview_selected is None or self.pending_seed_id is None or self.pending_label_id is None:
            self.log("No region to accept. Pick a seed first and wait until the region is ready.")
            return
        # Important: do not recompute on Accept.  The accepted labels must be
        # exactly the same full-resolution region that was used to draw the
        # preview.  Older versions recomputed here, which made the label view
        # suddenly show many more points than the preview.
        selected = np.asarray(self.pending_preview_selected, dtype=np.int64)
        self.log(f"Accept clicked. Applying the exact preview region: {selected.size} points.")
        self._apply_full_resolution_selection(selected, 0.0)

    def _apply_full_resolution_selection(self, selected: np.ndarray, elapsed: float) -> None:
        selected = np.asarray(selected, dtype=np.int64)
        selected = selected[(selected >= 0) & (selected < self.n)]
        if selected.size == 0:
            self._set_status("Selected region is empty. Nothing was changed.", busy=False)
            self.log("Accept ignored because selected region is empty.")
            return

        action = str(self.action_combo.currentData()) if hasattr(self, "action_combo") else "add_unlabeled"
        label_id = int(self.pending_label_id) if self.pending_label_id is not None else 0
        label_name = LABELS.get(label_id, "unknown")

        if action == "erase":
            selected_to_assign = selected[self.labels[selected] != 0]
            new_label_value = 0
            action_name = "erase"
            display_label_name = "unlabeled"
        elif action == "overwrite":
            selected_to_assign = selected
            new_label_value = label_id
            action_name = "relabel"
            display_label_name = label_name
        else:
            selected_to_assign = selected[self.labels[selected] == 0]
            new_label_value = label_id
            action_name = "add_unlabeled"
            display_label_name = label_name

        old_labels = self.labels[selected_to_assign].copy()
        if selected_to_assign.size > 0:
            self.labels[selected_to_assign] = int(new_label_value)
            self.undo_stack.append({
                "indices": selected_to_assign.copy(),
                "old_labels": old_labels,
                "action": action_name,
            })
        else:
            self.undo_stack.append({
                "indices": np.asarray([], dtype=np.int64),
                "old_labels": np.asarray([], dtype=np.int16),
                "action": action_name,
            })

        params = self.pending_params or self._current_params()
        record = {
            "seed_index": int(self.pending_seed_id) if self.pending_seed_id is not None else -1,
            "seed_xyz": self.xyz[int(self.pending_seed_id)].tolist() if self.pending_seed_id is not None else [],
            "label_id": int(label_id),
            "label_name": label_name,
            "action": action_name,
            "new_label_id": int(new_label_value),
            "new_label_name": display_label_name,
            "radius": float(params["radius"]),
            "z_band": float(params["z_band"]),
            "connect_gap": float(params["connect_gap"]),
            "candidate_count": int(selected.size),
            "accepted_count": int(selected_to_assign.size),
            "compute_time_sec": float(elapsed),
        }
        self.seed_records.append(record)

        accepted_count = int(record["accepted_count"])
        self.pending_seed_id = None
        self.pending_label_id = None
        self.pending_preview_selected = None
        self.pending_params = None

        if action_name == "erase":
            msg = f"Erased annotations for {accepted_count} points."
        elif action_name == "relabel":
            msg = f"Relabeled {accepted_count} points as {display_label_name}."
        else:
            msg = f"Added {accepted_count} unlabeled points as {display_label_name}."
        self._set_status(msg, busy=False)
        self.log(f"Accepted action={action_name}, label={display_label_name}, changed={accepted_count} / candidate={record['candidate_count']} points, time={elapsed:.3f}s.")
        self.show_labels()

    def reject_preview(self) -> None:
        self.pending_seed_id = None
        self.pending_label_id = None
        self.pending_preview_selected = None
        self.pending_params = None
        self._remove_actor("_region_actor")
        self._remove_actor("_seed_actor")
        self._hide_overlay_text()
        try:
            self.plotter.render()
        except Exception:
            pass
        self._set_status("Region rejected. Ready for next seed.", busy=False)
        self.log("Rejected current region. No labels were changed.")

    def region_from_seed(self, seed_id: int, label_id: int, params: dict, preview: bool = False) -> np.ndarray:
        return compute_region_indices(
            seed_id=seed_id,
            label_id=label_id,
            params=params,
            preview=preview,
            xyz=self.xyz,
            colors_f32=self.colors_f32,
            xy_tree=self.xy_tree,
            display_idx=self.display_idx,
            display_xy_tree=self.display_xy_tree,
        )

    def undo_last_seed(self) -> None:
        if not self.undo_stack:
            self.log("No accepted action to undo.")
            return
        last = self.undo_stack.pop()
        idx = np.asarray(last.get("indices", []), dtype=np.int64)
        old = np.asarray(last.get("old_labels", []), dtype=np.int16)
        if idx.size > 0:
            self.labels[idx] = old
        if self.seed_records:
            self.seed_records.pop()
        self.reject_preview()
        self.show_labels()
        self._set_status("Undo complete.", busy=False)
        self.log(f"Undid last action ({last.get('action', 'unknown')}); restored {idx.size} points.")

    def save_outputs(self) -> None:
        out_dir = ensure_dir(self.args.out_dir)
        npz_path = os.path.join(out_dir, "semantic_user_annotations.npz")
        save_npz_xyzrgb(
            npz_path,
            self.xyz,
            self.colors,
            user_labels=self.labels,
            label_names=np.array([LABELS[i] for i in sorted(LABELS)]),
        )
        write_json(os.path.join(out_dir, "user_seeds.json"), {"seeds": self.seed_records})

        label_colors = make_label_colors(self.labels)
        ply_path = os.path.join(out_dir, "semantic_user_annotation_labels.ply")
        if self.n <= self.args.max_full_ply_points:
            save_ply_xyzrgb(ply_path, self.xyz, label_colors)
        else:
            idx = random_downsample_indices(self.n, self.args.max_full_ply_points, seed=21)
            save_ply_xyzrgb(ply_path, self.xyz[idx], label_colors[idx])

        rows = []
        for lab in np.unique(self.labels):
            rows.append({
                "label_id": int(lab),
                "label_name": LABELS.get(int(lab), "unknown"),
                "count": int(np.sum(self.labels == lab)),
            })
        save_stats_csv(os.path.join(out_dir, "semantic_user_annotation_stats.csv"), rows)
        self.log(f"Saved annotations to {npz_path}")
        self.log(f"Saved label-colored PLY to {ply_path}")
        if self.pending_preview_selected is not None:
            self.log("Note: there is still an unaccepted region. It was not saved.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene_npz", default="output/03_aligned_scene/vslam_aligned_dt_points.npz")
    p.add_argument("--geometry_npz", default="output/04_geometry_filter/static_geometry_prior.npz")
    p.add_argument("--out_dir", default="output/05_user_annotation")
    p.add_argument("--max_display_points", type=int, default=120000)
    p.add_argument("--max_boundary_points", type=int, default=100000)
    p.add_argument("--max_preview_points", type=int, default=25000)
    p.add_argument("--max_full_ply_points", type=int, default=250000)
    p.add_argument("--max_component_points", type=int, default=120000)
    p.add_argument("--point_size", type=int, default=3)
    p.add_argument("--hover_point_size", type=int, default=5)
    p.add_argument("--seed_point_size", type=int, default=6)
    p.add_argument("--reference_z", type=float, default=0.02)
    p.add_argument("--default_region_radius", type=float, default=2.00)
    p.add_argument("--default_z_band", type=float, default=2.00)
    p.add_argument("--default_connect_gap", type=float, default=0.50)
    p.add_argument("--seed_color_scale", type=float, default=75.0)
    p.add_argument("--edge_color_scale", type=float, default=75.0)
    p.add_argument("--w_seed_color", type=float, default=0.18)
    p.add_argument("--w_edge_color", type=float, default=0.18)
    p.add_argument("--w_z", type=float, default=0.15)
    p.add_argument("--max_score", type=float, default=0.75)
    p.add_argument("--dbscan_eps", type=float, default=0.48)
    p.add_argument("--dbscan_min_samples", type=int, default=5)
    p.add_argument("--ensemble_threshold", type=float, default=0.64)
    p.add_argument("--w_graph", type=float, default=0.12)
    p.add_argument("--w_dbscan", type=float, default=0.30)
    p.add_argument("--w_classifier", type=float, default=0.38)
    p.add_argument("--w_color", type=float, default=0.08)
    p.add_argument("--w_height", type=float, default=0.08)
    p.add_argument("--pick_tolerance", type=float, default=0.012)
    p.add_argument("--max_hover_distance", type=float, default=0.045)
    p.add_argument("--hover_update_sec", type=float, default=0.025)
    p.add_argument("--panel_width", type=int, default=520)
    p.add_argument("--panel_max_width", type=int, default=720)
    p.add_argument("--button_font_size", type=int, default=18)
    p.add_argument("--button_height", type=int, default=48)
    p.add_argument("--control_font_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--color_order",
        type=str,
        default="bgr",
        choices=["rgb", "bgr"],
        help=(
            "Color channel order of the input scene_npz colors. "
            "Use 'bgr' if orange/brown appears blue. "
            "Use 'rgb' if colors are already correct."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    app = QtWidgets.QApplication(sys.argv)
    w = SeedAnnotator(args)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()