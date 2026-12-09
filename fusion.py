#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 类无关匈牙利匹配多帧融合。

仅依赖 numpy/cv2。匹配综合 IoU、中心距离、尺寸相似度、深度差。
关闭后回退 cv_core.fuse_detections_vote。
"""
from __future__ import annotations

import numpy as np

from config import (
    DEPTH_DIFF_FUSION,
    IOU_FUSION,
    MATCH_COST_THRESHOLD,
    MATCH_DEPTH_DIFF_MAX,
    MATCH_DEPTH_WEIGHT,
    MATCH_IOU_WEIGHT,
    MATCH_CENTER_WEIGHT,
    MATCH_SIZE_WEIGHT,
    VOTE_MIN_HITS,
)


def compute_iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter + 1e-6)


def _center(bbox):
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def _size_diag(bbox):
    w = max(1, bbox[2] - bbox[0])
    h = max(1, bbox[3] - bbox[1])
    return float(np.sqrt(w * w + h * h))


def _match_cost(track_det, det):
    iou = compute_iou(track_det['bbox'], det['bbox'])
    cx1, cy1 = _center(track_det['bbox'])
    cx2, cy2 = _center(det['bbox'])
    dist = float(np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2))
    diag = 0.5 * (_size_diag(track_det['bbox']) + _size_diag(det['bbox']))
    center_norm = dist / max(60.0, diag)   # 小目标时避免中心距离权重过大

    area1 = (track_det['bbox'][2] - track_det['bbox'][0]) * (track_det['bbox'][3] - track_det['bbox'][1])
    area2 = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
    size_ratio = min(area1, area2) / max(area1, area2) if max(area1, area2) > 0 else 0.0

    depth_diff = abs(track_det.get('depth', 0) - det.get('depth', 0))
    depth_norm = min(1.0, depth_diff / 1000.0)

    cost = (
        MATCH_IOU_WEIGHT * (1.0 - iou)
        + MATCH_CENTER_WEIGHT * center_norm
        + MATCH_SIZE_WEIGHT * (1.0 - size_ratio)
        + MATCH_DEPTH_WEIGHT * depth_norm
    )

    # 深度差硬约束
    if depth_diff > MATCH_DEPTH_DIFF_MAX:
        cost += 10.0

    return cost


def linear_sum_assignment(cost_matrix):
    """纯 Python/numpy 版匈牙利算法。

    输入二维代价矩阵，返回 [(row, col), ...]。
    不依赖 scipy。
    """
    cost = np.asarray(cost_matrix, dtype=float)
    if cost.size == 0:
        return []

    n, m = cost.shape
    size = max(n, m)
    max_val = float(np.max(cost)) if cost.size else 0.0
    a = np.full((size, size), max_val + 1.0, dtype=float)
    a[:n, :m] = cost

    u = np.zeros(size + 1)
    v = np.zeros(size + 1)
    p = np.zeros(size + 1, dtype=int)
    way = np.zeros(size + 1, dtype=int)

    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = np.full(size + 1, np.inf)
        used = np.zeros(size + 1, dtype=bool)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break

        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    result = []
    for j in range(1, size + 1):
        i = p[j]
        if i != 0 and i <= n and j <= m:
            result.append((i - 1, j - 1))
    return result


def fuse_detections_hungarian(all_dets_list, iou_thresh=IOU_FUSION,
                              depth_diff_thresh=DEPTH_DIFF_FUSION,
                              min_hits=VOTE_MIN_HITS):
    """类无关多帧融合：匈牙利匹配 + 投票。"""
    if not all_dets_list:
        return []

    num_frames = len(all_dets_list)
    adaptive_min_hits = min(min_hits, num_frames)

    # 初始化轨迹
    tracks = []
    for d in all_dets_list[0]:
        tracks.append({
            'dets': [d],
            'bbox': d['bbox'],
            'depth': d.get('depth', 0),
        })

    # 逐帧匹配
    for frame_idx in range(1, num_frames):
        dets = all_dets_list[frame_idx]
        if not dets:
            continue
        if not tracks:
            for d in dets:
                tracks.append({'dets': [d], 'bbox': d['bbox'], 'depth': d.get('depth', 0)})
            continue

        cost = np.zeros((len(tracks), len(dets)), dtype=float)
        for ti, track in enumerate(tracks):
            for di, det in enumerate(dets):
                cost[ti, di] = _match_cost(track, det)

        assignments = linear_sum_assignment(cost)
        matched_dets = set()
        matched_tracks = set()

        for ti, di in assignments:
            if cost[ti, di] <= MATCH_COST_THRESHOLD:
                tracks[ti]['dets'].append(dets[di])
                tracks[ti]['bbox'] = dets[di]['bbox']
                tracks[ti]['depth'] = dets[di].get('depth', tracks[ti]['depth'])
                matched_dets.add(di)
                matched_tracks.add(ti)

        # 未匹配检测开新轨迹
        for di, d in enumerate(dets):
            if di not in matched_dets:
                tracks.append({'dets': [d], 'bbox': d['bbox'], 'depth': d.get('depth', 0)})

    # 投票输出
    fused = []
    for track in tracks:
        same_instance = track['dets']
        if len(same_instance) < adaptive_min_hits:
            continue

        class_counts = {}
        for d in same_instance:
            cls = d.get('refined_class', d['class'])
            class_counts[cls] = class_counts.get(cls, 0) + 1

        voted_class = max(
            class_counts.items(),
            key=lambda x: (
                x[1],
                next(d['conf'] for d in same_instance
                     if d.get('refined_class', d['class']) == x[0]),
            ),
        )[0]

        avg_bbox = np.mean([d['bbox'] for d in same_instance], axis=0).astype(int).tolist()
        best_conf = max(d['conf'] for d in same_instance)
        depth = float(np.median([d.get('depth', 0) for d in same_instance]))
        depth_object_count = max((d.get('depth_object_count', 1) for d in same_instance), default=1)

        fused.append({
            'bbox': avg_bbox,
            'conf': best_conf,
            'class': voted_class,
            'depth': depth,
            'depth_object_count': depth_object_count,
        })

    return fused
