#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Object-aware seed region proposal for Stage 05 GUI.

Version: FAST_SUPERVOXEL_v4

Main changes from the previous protected-object version:
1. Protected objects no longer rely on a large graph component.  Graph
   connectivity is only a necessary condition; the final region also needs
   support from DBSCAN and/or a local classifier.
2. DBSCAN is performed in a physically scaled feature space instead of using
   StandardScaler.  This avoids the common failure where a whole dense floor
   patch becomes one large normalized cluster.
3. Protected objects use automatic floor-leakage suppression.  If the clicked
   seed is clearly above the local floor, points near the floor are blocked.
   This is designed for tables/chairs/water dispensers and is the main fix for
   the circular over-selection shown in the GUI.
4. Local classifier features include geometry, RGB, relative height to seed,
   local floor height, and polar position.  RandomForest is used when available.
5. Dynamic removal is intentionally more recall-oriented, because people are
   multi-color and irregular.  Protected objects are precision-oriented.

This file is intentionally classical/interactive.  A PointNet/PointNet++ model
would require a trained model and labeled data from this environment.  In this
version, the expensive radius-graph stage is replaced by a kNN/supervoxel-style
path expansion so large connectivity parameters no longer explode runtime.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import heapq
import numpy as np
from scipy.spatial import cKDTree

try:
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    DBSCAN = None
    StandardScaler = None
    LinearSVC = None
    LinearDiscriminantAnalysis = None
    RandomForestClassifier = None
    ExtraTreesClassifier = None
    SKLEARN_AVAILABLE = False

try:
    from scene_semiauto_common import LABEL_IDS
except Exception:  # pragma: no cover
    LABEL_IDS = {
        "protected_object": 10,
        "dynamic_remove": 20,
        "ceiling_remove": 21,
        "manual_remove": 22,
        "manual_floor_hint": 30,
    }


@dataclass
class RegionDebugInfo:
    candidate_count: int = 0
    selected_count: int = 0
    graph_count: int = 0
    dbscan_count: int = 0
    classifier_used: str = "none"
    classifier_count: int = 0
    floor_blocked_count: int = 0
    sklearn_available: bool = SKLEARN_AVAILABLE
    graph_method: str = "knn_path"
    effective_gap: float = 0.0
    dbscan_limited: int = 0


LAST_DEBUG = RegionDebugInfo()


def _label_name(label_id: int) -> str:
    for k, v in LABEL_IDS.items():
        if int(v) == int(label_id):
            return str(k)
    return "unknown"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _soft_color_similarity(rgb: np.ndarray, seed_rgb: np.ndarray, scale: float) -> np.ndarray:
    diff = np.linalg.norm(rgb.astype(np.float32) - seed_rgb.astype(np.float32)[None, :], axis=1)
    scale = max(float(scale), 1.0)
    return np.exp(-diff / scale)


def _query_local_candidates(xyz: np.ndarray, xy_tree: cKDTree, seed_id: int, radius: float, z_band: float) -> np.ndarray:
    seed_xyz = xyz[int(seed_id)]
    local = xy_tree.query_ball_point(seed_xyz[:2], r=float(radius))
    if not local:
        return np.array([int(seed_id)], dtype=np.int64)
    cand = np.asarray(local, dtype=np.int64)
    if not np.any(cand == int(seed_id)):
        cand = np.concatenate([cand, np.array([int(seed_id)], dtype=np.int64)])
    keep = np.abs(xyz[cand, 2] - seed_xyz[2]) <= float(z_band)
    cand = cand[keep]
    if cand.size == 0:
        return np.array([int(seed_id)], dtype=np.int64)
    if not np.any(cand == int(seed_id)):
        cand = np.concatenate([cand, np.array([int(seed_id)], dtype=np.int64)])
    return cand.astype(np.int64, copy=False)


def _estimate_local_floor(local_xyz: np.ndarray, seed_xyz: np.ndarray) -> Tuple[float, float]:
    """Return local floor z and seed height above it.

    We avoid RANSAC here because the local cloud may be noisy.  A low percentile
    is enough for leakage suppression: it only needs to know whether the seed is
    clearly above a nearby floor-like layer.
    """
    if local_xyz.shape[0] == 0:
        return float(seed_xyz[2]), 0.0
    z = local_xyz[:, 2]
    floor_z = float(np.percentile(z, 6.0))
    return floor_z, float(seed_xyz[2] - floor_z)


def _build_features(local_xyz: np.ndarray, local_rgb: np.ndarray, seed_xyz: np.ndarray, seed_rgb: np.ndarray, floor_z: float) -> np.ndarray:
    rel = local_xyz - seed_xyz[None, :]
    dist3 = np.linalg.norm(rel, axis=1)
    distxy = np.linalg.norm(rel[:, :2], axis=1)
    dz = rel[:, 2]
    abs_dz = np.abs(dz)
    rgb = local_rgb.astype(np.float32) / 255.0
    rgb_diff = np.linalg.norm(local_rgb.astype(np.float32) - seed_rgb.astype(np.float32)[None, :], axis=1) / 255.0
    height_from_floor = local_xyz[:, 2] - float(floor_z)
    angle = np.arctan2(rel[:, 1], rel[:, 0])
    feats = np.column_stack([
        rel[:, 0], rel[:, 1], rel[:, 2],
        distxy, dist3, dz, abs_dz,
        height_from_floor,
        np.cos(angle), np.sin(angle),
        rgb[:, 0], rgb[:, 1], rgb[:, 2], rgb_diff,
    ])
    return feats.astype(np.float32)


def _path_cost_component(
    local_xyz: np.ndarray,
    local_rgb: np.ndarray,
    seed_local: int,
    *,
    gap: float,
    edge_color_scale: float,
    edge_z_gap: float,
    profile: str,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fast kNN Dijkstra-style graph expansion.

    Older versions used ``query_ball_point`` for every visited point.  When the
    user raised connectivity gap to values such as 0.5 m, each query returned a
    very large neighborhood and runtime could jump to minutes.  This version
    builds a bounded k-nearest-neighbor graph instead.  The user's gap still
    controls how far a step may jump, but each point examines only a small fixed
    number of neighbors, so runtime is approximately O(N log N + K * visited).
    """
    n = int(local_xyz.shape[0])
    mask = np.zeros(n, dtype=bool)
    path_cost = np.full(n, np.inf, dtype=np.float64)
    if n == 0:
        return mask, path_cost, 0.0

    raw_gap = max(float(gap), 1e-4)
    if profile == "protected":
        # Protected object selection should be precise.  A very large user gap
        # is interpreted as tolerance, not permission to flood through floors.
        effective_gap = min(max(raw_gap, 0.06), 0.20)
        max_path_cost = 5.4
        color_w = 0.40
        z_w = 1.15
        k_neighbors = 18
    elif profile == "dynamic":
        effective_gap = min(max(raw_gap, 0.08), 0.32)
        max_path_cost = 8.5
        color_w = 0.12
        z_w = 0.55
        k_neighbors = 28
    else:
        effective_gap = min(max(raw_gap, 0.08), 0.26)
        max_path_cost = 7.0
        color_w = 0.18
        z_w = 0.75
        k_neighbors = 22

    edge_z_gap = max(float(edge_z_gap), 0.05)
    tree = cKDTree(local_xyz)
    k = min(int(k_neighbors) + 1, n)
    try:
        nn_dist, nn_ind = tree.query(local_xyz, k=k, workers=-1)
    except TypeError:
        nn_dist, nn_ind = tree.query(local_xyz, k=k)
    if k == 1:
        nn_dist = nn_dist[:, None]
        nn_ind = nn_ind[:, None]

    pq = [(0.0, int(seed_local))]
    path_cost[int(seed_local)] = 0.0
    count = 0
    while pq:
        cost_i, i = heapq.heappop(pq)
        if cost_i != path_cost[i]:
            continue
        if cost_i > max_path_cost:
            continue
        if not mask[i]:
            mask[i] = True
            count += 1
            if count >= int(max_points):
                break

        pi = local_xyz[i]
        ci = local_rgb[i].astype(np.float32)
        for d, j in zip(nn_dist[i], nn_ind[i]):
            j = int(j)
            if j == i or not np.isfinite(d) or float(d) > effective_gap:
                continue
            spatial = float(d) / effective_gap
            dz = abs(float(local_xyz[j, 2] - pi[2])) / edge_z_gap
            cd = float(np.linalg.norm(local_rgb[j].astype(np.float32) - ci)) / max(float(edge_color_scale), 1.0)
            step = 0.62 * spatial + z_w * dz + color_w * cd
            new_cost = cost_i + step
            if new_cost < path_cost[j] and new_cost <= max_path_cost:
                path_cost[j] = new_cost
                heapq.heappush(pq, (new_cost, j))
    return mask, path_cost, float(effective_gap)

def _dbscan_seed_cluster(
    local_xyz: np.ndarray,
    local_rgb: np.ndarray,
    seed_local: int,
    *,
    eps: float,
    min_samples: int,
    profile: str,
    floor_z: float,
    seed_height_above_floor: float,
    max_dbscan_points: int = 26000,
) -> Tuple[np.ndarray, int]:
    """Return DBSCAN seed cluster and whether DBSCAN was limited.

    DBSCAN on 100k+ local candidates can dominate runtime.  For interactive GUI
    use, clustering the nearest physical neighborhood is enough because the
    final region must remain seed-connected anyway.
    """
    n = int(local_xyz.shape[0])
    out = np.zeros(n, dtype=bool)
    if n <= 3 or not SKLEARN_AVAILABLE:
        out[int(seed_local)] = True
        return out, 0

    limited = 0
    idx = np.arange(n, dtype=np.int64)
    if n > int(max_dbscan_points):
        seed_xy = local_xyz[int(seed_local), :2]
        dxy = np.linalg.norm(local_xyz[:, :2] - seed_xy[None, :], axis=1)
        keep = np.argpartition(dxy, int(max_dbscan_points) - 1)[: int(max_dbscan_points)]
        if not np.any(keep == int(seed_local)):
            keep[0] = int(seed_local)
        idx = np.asarray(keep, dtype=np.int64)
        limited = 1

    X = local_xyz[idx]
    C = local_rgb[idx]
    local_seed = int(np.where(idx == int(seed_local))[0][0])

    try:
        if profile == "protected":
            xy_scale = max(float(eps), 0.10)
            z_scale = 0.18 if seed_height_above_floor > 0.22 else 0.28
            color_scale = 120.0
        elif profile == "dynamic":
            xy_scale = max(float(eps), 0.12)
            z_scale = 0.40
            color_scale = 240.0
        else:
            xy_scale = max(float(eps), 0.12)
            z_scale = 0.30
            color_scale = 200.0

        rel_floor = (X[:, 2] - float(floor_z))[:, None]
        f = np.column_stack([
            X[:, 0:2] / xy_scale,
            X[:, 2:3] / z_scale,
            rel_floor / max(z_scale, 1e-3),
            C.astype(np.float32) / color_scale,
        ])
        labels = DBSCAN(eps=1.0, min_samples=int(min_samples), n_jobs=-1).fit_predict(f)
        seed_lab = int(labels[local_seed])
        if seed_lab >= 0:
            out[idx[labels == seed_lab]] = True
        else:
            out[int(seed_local)] = True
    except Exception:
        out[int(seed_local)] = True
    return out, limited

def _local_classifier_score(
    local_xyz: np.ndarray,
    local_rgb: np.ndarray,
    seed_local: int,
    *,
    radius: float,
    connect_gap: float,
    method: str,
    profile: str,
    floor_z: float,
    seed_height_above_floor: float,
) -> Tuple[np.ndarray, str]:
    n = int(local_xyz.shape[0])
    if n < 35 or not SKLEARN_AVAILABLE:
        return np.zeros(n, dtype=np.float64), "none"

    seed_xyz = local_xyz[int(seed_local)]
    seed_rgb = local_rgb[int(seed_local)]
    rel = local_xyz - seed_xyz[None, :]
    rel_dist = np.linalg.norm(rel, axis=1)
    rel_xy = np.linalg.norm(rel[:, :2], axis=1)
    dz_abs = np.abs(rel[:, 2])
    rgb_dist = np.linalg.norm(local_rgb.astype(np.float32) - seed_rgb.astype(np.float32)[None, :], axis=1)
    height_from_floor = local_xyz[:, 2] - float(floor_z)

    if profile == "protected":
        pos_radius = max(float(connect_gap) * 1.25, min(float(radius) * 0.075, 0.18))
        neg_inner = max(float(radius) * 0.30, pos_radius * 2.4)
    elif profile == "dynamic":
        pos_radius = max(float(connect_gap) * 2.2, min(float(radius) * 0.20, 0.42))
        neg_inner = max(float(radius) * 0.55, pos_radius * 2.0)
    else:
        pos_radius = max(float(connect_gap) * 1.7, min(float(radius) * 0.16, 0.32))
        neg_inner = max(float(radius) * 0.45, pos_radius * 2.0)

    positive = rel_dist <= pos_radius
    if profile == "dynamic":
        positive |= (rel_xy <= pos_radius * 1.2) & (dz_abs <= pos_radius * 2.0)

    negative = rel_xy >= neg_inner

    # For protected objects, explicitly teach the classifier what leakage looks
    # like: floor-level points and far same-radius background.
    if profile == "protected":
        if seed_height_above_floor > 0.22:
            negative |= height_from_floor < max(0.10, seed_height_above_floor * 0.35)
        negative |= (rel_xy >= pos_radius * 2.0) & ((dz_abs > 0.20) | (rgb_dist > 85.0))

    if int(np.sum(positive)) < 6 or int(np.sum(negative)) < 10:
        return np.zeros(n, dtype=np.float64), "none"

    rng = np.random.default_rng(20240624)
    pos_idx = np.flatnonzero(positive)
    neg_idx = np.flatnonzero(negative)
    if pos_idx.size > 650:
        pos_idx = rng.choice(pos_idx, size=650, replace=False)
    if neg_idx.size > 3000:
        neg_idx = rng.choice(neg_idx, size=3000, replace=False)

    feats = _build_features(local_xyz, local_rgb, seed_xyz, seed_rgb, floor_z)
    train_idx = np.concatenate([pos_idx, neg_idx])
    y = np.concatenate([np.ones(pos_idx.size, dtype=np.int32), np.zeros(neg_idx.size, dtype=np.int32)])

    try:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(feats[train_idx])
        X_all = scaler.transform(feats)
        m = method.lower().strip()
        if m in ("auto", "rf", "random_forest") and RandomForestClassifier is not None:
            clf = RandomForestClassifier(
                n_estimators=140,
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=20240624,
            )
            clf.fit(X_train, y)
            return clf.predict_proba(X_all)[:, 1].astype(np.float64), "rf"
        if m in ("extra", "extratrees") and ExtraTreesClassifier is not None:
            clf = ExtraTreesClassifier(
                n_estimators=180,
                max_depth=14,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=20240624,
            )
            clf.fit(X_train, y)
            return clf.predict_proba(X_all)[:, 1].astype(np.float64), "extra"
        if m == "lda" and LinearDiscriminantAnalysis is not None:
            clf = LinearDiscriminantAnalysis()
            clf.fit(X_train, y)
            if hasattr(clf, "predict_proba"):
                return clf.predict_proba(X_all)[:, 1].astype(np.float64), "lda"
            return _sigmoid(clf.decision_function(X_all)).astype(np.float64), "lda"
        if LinearSVC is not None:
            clf = LinearSVC(class_weight="balanced", max_iter=6000)
            clf.fit(X_train, y)
            return _sigmoid(clf.decision_function(X_all)).astype(np.float64), "svm"
    except Exception:
        pass
    return np.zeros(n, dtype=np.float64), "none"


def _seed_connected_cleanup(local_xyz: np.ndarray, seed_local: int, initial_mask: np.ndarray, gap: float, max_points: int) -> np.ndarray:
    n = int(local_xyz.shape[0])
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    if not bool(initial_mask[int(seed_local)]):
        out[int(seed_local)] = True
        return out
    tree = cKDTree(local_xyz)
    q = deque([int(seed_local)])
    out[int(seed_local)] = True
    count = 1
    while q:
        i = q.popleft()
        nb = tree.query_ball_point(local_xyz[i], r=float(gap))
        for j in nb:
            j = int(j)
            if out[j] or not initial_mask[j]:
                continue
            out[j] = True
            count += 1
            q.append(j)
            if count >= int(max_points):
                return out
    return out


def _cap_far_leakage(local_xyz: np.ndarray, seed_local: int, mask: np.ndarray, radius: float, profile: str) -> np.ndarray:
    """Remove suspicious far tails for protected objects.

    This is a conservative UX feature: if the candidate becomes a large filled
    disk around the seed, cap it using the selected-set distance distribution.
    It should rarely affect dynamic objects.
    """
    if profile != "protected" or int(np.sum(mask)) < 80:
        return mask
    seed_xy = local_xyz[int(seed_local), :2]
    dxy = np.linalg.norm(local_xyz[:, :2] - seed_xy[None, :], axis=1)
    selected_d = dxy[mask]
    if selected_d.size < 20:
        return mask
    p85 = float(np.percentile(selected_d, 85.0))
    # If the region fills almost the whole search radius, it is probably leaking.
    if p85 > float(radius) * 0.72:
        cap = max(float(radius) * 0.55, float(np.percentile(selected_d, 65.0)))
        mask = mask & (dxy <= cap)
        mask[int(seed_local)] = True
    return mask


def _conservative_boundary_expand(
    local_xyz: np.ndarray,
    local_rgb: np.ndarray,
    seed_local: int,
    mask: np.ndarray,
    support_mask: np.ndarray,
    floor_block: np.ndarray,
    *,
    effective_gap: float,
    max_iter: int = 2,
) -> np.ndarray:
    """Add nearby supported points without allowing large flood fill.

    This is meant for table surfaces where the precise protected-object region
    is almost correct but misses a thin nearby portion.  It expands only from
    the current selected boundary and only into points that already have a
    non-graph cue such as classifier/DBSCAN/color/height support.
    """
    out = mask.copy()
    if int(np.sum(out)) == 0:
        out[int(seed_local)] = True
    gap = min(max(float(effective_gap) * 1.35, 0.10), 0.28)
    tree = cKDTree(local_xyz)
    for _ in range(int(max_iter)):
        src = np.flatnonzero(out)
        if src.size == 0:
            break
        # Limit expansion frontier for speed.
        if src.size > 12000:
            rng = np.random.default_rng(20240624)
            src = rng.choice(src, size=12000, replace=False)
        grow = np.zeros(out.shape[0], dtype=bool)
        for i in src:
            nb = tree.query_ball_point(local_xyz[int(i)], r=gap)
            if nb:
                grow[np.asarray(nb, dtype=np.int64)] = True
        add = grow & (~out) & support_mask & (~floor_block)
        if not np.any(add):
            break
        out |= add
    out[int(seed_local)] = True
    return out

def compute_region_indices(
    *,
    seed_id: int,
    label_id: int,
    params: Dict,
    preview: bool,
    xyz: np.ndarray,
    colors_f32: np.ndarray,
    xy_tree: cKDTree,
    display_idx: Optional[np.ndarray] = None,
    display_xy_tree: Optional[cKDTree] = None,
) -> np.ndarray:
    del preview, display_idx, display_xy_tree
    global LAST_DEBUG

    seed_id = int(seed_id)
    label = _label_name(int(label_id))
    if label == "dynamic_remove":
        # v6: dynamic_remove now intentionally uses the same precise
        # seed-region algorithm profile as protected_object.  The saved label
        # is still dynamic_remove, so later correction/removal behavior is
        # unchanged; only the interactive region proposal becomes more precise.
        profile = "protected"
    elif label in ("ceiling_remove", "manual_remove"):
        profile = "remove"
    else:
        profile = "protected"

    radius = float(params.get("radius", 1.0))
    z_band = float(params.get("z_band", max(0.5, min(radius, 1.0))))
    connect_gap = float(params.get("connect_gap", max(0.07, radius * 0.06)))
    max_points = int(params.get("max_component_points", 120000))

    seed_color_scale = float(params.get("seed_color_scale", params.get("seed_color_scale", 60.0)))
    edge_color_scale = float(params.get("edge_color_scale", params.get("neighbor_color_scale", 45.0)))
    dbscan_eps = float(params.get("dbscan_eps", 0.28))
    dbscan_min_samples = int(params.get("dbscan_min_samples", 5))
    classifier_method = str(params.get("classifier_method", "auto"))

    user_threshold = float(params.get("ensemble_threshold", params.get("growth_threshold", 0.62)))
    if profile == "protected":
        threshold = max(user_threshold, 0.64)
        clf_min = 0.58
    elif profile == "dynamic":
        threshold = max(user_threshold, 0.38)
        clf_min = 0.38
    else:
        threshold = max(user_threshold, 0.44)
        clf_min = 0.44

    candidate = _query_local_candidates(xyz, xy_tree, seed_id, radius, z_band)
    if candidate.size <= 1:
        LAST_DEBUG = RegionDebugInfo(candidate_count=int(candidate.size), selected_count=int(candidate.size))
        return candidate.astype(np.int64, copy=False)

    local_xyz = xyz[candidate]
    local_rgb = colors_f32[candidate]
    seed_local = int(np.where(candidate == seed_id)[0][0])
    seed_xyz = local_xyz[seed_local]
    seed_rgb = local_rgb[seed_local]
    floor_z, seed_h = _estimate_local_floor(local_xyz, seed_xyz)

    # Individual graph edges should be locally smooth even if the search z band
    # is large enough for a tall object.
    edge_z_gap = float(params.get("edge_z_gap", max(connect_gap * 1.35, 0.09)))

    graph_mask, path_cost, effective_gap = _path_cost_component(
        local_xyz,
        local_rgb,
        seed_local,
        gap=connect_gap,
        edge_color_scale=edge_color_scale,
        edge_z_gap=edge_z_gap,
        profile=profile,
        max_points=max_points,
    )
    dbscan_mask, dbscan_limited = _dbscan_seed_cluster(
        local_xyz,
        local_rgb,
        seed_local,
        eps=dbscan_eps,
        min_samples=dbscan_min_samples,
        profile=profile,
        floor_z=floor_z,
        seed_height_above_floor=seed_h,
        max_dbscan_points=int(params.get("max_dbscan_points", 26000)),
    )
    clf_score, clf_name = _local_classifier_score(
        local_xyz,
        local_rgb,
        seed_local,
        radius=radius,
        connect_gap=connect_gap,
        method=classifier_method,
        profile=profile,
        floor_z=floor_z,
        seed_height_above_floor=seed_h,
    )

    color_score = _soft_color_similarity(local_rgb, seed_rgb, seed_color_scale)
    height_from_floor = local_xyz[:, 2] - float(floor_z)
    seed_height_score = np.exp(-np.abs(local_xyz[:, 2] - seed_xyz[2]) / max(z_band * 0.35, 0.08))
    path_score = np.exp(-np.minimum(path_cost, 12.0) / 4.0)

    learned_score = params.get("learned_score", None)
    if isinstance(learned_score, np.ndarray) and learned_score.shape[0] == local_xyz.shape[0]:
        learned_score = np.asarray(learned_score, dtype=np.float64)
    else:
        learned_score = np.zeros(local_xyz.shape[0], dtype=np.float64)

    if profile == "protected":
        weights = dict(
            graph=float(params.get("w_graph", 0.12)),
            dbscan=float(params.get("w_dbscan", 0.30)),
            clf=float(params.get("w_classifier", 0.38)),
            color=float(params.get("w_color", 0.08)),
            height=float(params.get("w_height", 0.08)),
            learned=float(params.get("w_learned", 0.04)),
        )
    elif profile == "dynamic":
        weights = dict(graph=0.28, dbscan=0.18, clf=0.34, color=0.02, height=0.08, learned=0.10)
    else:
        weights = dict(graph=0.22, dbscan=0.22, clf=0.30, color=0.04, height=0.12, learned=0.10)

    if clf_name == "none":
        if profile == "protected":
            weights["dbscan"] += weights["clf"] * 0.90
            weights["graph"] += weights["clf"] * 0.10
            threshold = max(threshold, 0.68)
        else:
            weights["graph"] += weights["clf"] * 0.60
            weights["dbscan"] += weights["clf"] * 0.40
        weights["clf"] = 0.0

    if not np.any(dbscan_mask):
        weights["clf"] += weights["dbscan"] * 0.80
        weights["graph"] += weights["dbscan"] * 0.20
        weights["dbscan"] = 0.0

    denom = max(sum(weights.values()), 1e-9)
    score = (
        weights["graph"] * path_score
        + weights["dbscan"] * dbscan_mask.astype(np.float64)
        + weights["clf"] * clf_score
        + weights["color"] * color_score
        + weights["height"] * seed_height_score
        + weights["learned"] * learned_score
    ) / denom

    floor_block = np.zeros(local_xyz.shape[0], dtype=bool)
    if profile == "protected" and seed_h > 0.22:
        # Main leakage blocker for tables/chairs/etc.  If seed is above local
        # floor, do not allow the floor layer to be included.  The threshold is
        # intentionally conservative so object legs are not completely removed.
        floor_limit = max(0.10, min(0.22, seed_h * 0.40))
        floor_block = height_from_floor < floor_limit

    if profile == "protected":
        # A protected object must be path-connected and supported by at least
        # one non-graph cue.  This avoids the "solid search disk" failure.
        semantic_cue = (clf_score >= clf_min) | dbscan_mask | (color_score >= 0.55) | (learned_score >= 0.50)
        initial = graph_mask & semantic_cue & (score >= threshold) & (~floor_block)
    elif profile == "dynamic":
        initial = graph_mask & ((score >= threshold) | (clf_score >= clf_min) | dbscan_mask)
    else:
        initial = graph_mask & ((score >= threshold) | (clf_score >= clf_min) | dbscan_mask)

    initial[int(seed_local)] = True

    cleanup_gap = effective_gap * (1.00 if profile == "protected" else 1.25)
    final = _seed_connected_cleanup(local_xyz, seed_local, initial, cleanup_gap, max_points)
    if profile == "protected":
        support_for_expand = (clf_score >= max(0.42, clf_min - 0.12)) | dbscan_mask | ((color_score >= 0.28) & (seed_height_score >= 0.38))
        final = _conservative_boundary_expand(local_xyz, local_rgb, seed_local, final, support_for_expand, floor_block, effective_gap=effective_gap, max_iter=int(params.get("boundary_expand_iter", 2)))
        final = _seed_connected_cleanup(local_xyz, seed_local, final, min(max(effective_gap * 1.35, 0.10), 0.28), max_points)
    final = _cap_far_leakage(local_xyz, seed_local, final, radius, profile)
    final[int(seed_local)] = True

    selected = candidate[final]
    if selected.size == 0:
        selected = np.array([seed_id], dtype=np.int64)

    LAST_DEBUG = RegionDebugInfo(
        candidate_count=int(candidate.size),
        selected_count=int(selected.size),
        graph_count=int(np.sum(graph_mask)),
        dbscan_count=int(np.sum(dbscan_mask)),
        classifier_used=str(clf_name),
        classifier_count=int(np.sum(clf_score >= clf_min)),
        floor_blocked_count=int(np.sum(floor_block)),
        sklearn_available=SKLEARN_AVAILABLE,
        graph_method="knn_path",
        effective_gap=float(effective_gap),
        dbscan_limited=int(dbscan_limited),
    )
    return selected.astype(np.int64, copy=False)
