#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 深度连通域 / 深度边缘 / 照片干扰过滤。

仅依赖 cv2/numpy。所有功能可通过 config 开关关闭，关闭后回退原方案。
"""
from __future__ import annotations

import cv2
import numpy as np

from config import (
    DEPTH_CC_DEPTH_TOL,
    DEPTH_CC_MIN_AREA_RATIO,
    PHOTO_DEPTH_EDGE_MIN,
    PHOTO_DROP_CONF,
    PHOTO_FLAT_VAR_MAX,
    PHOTO_PENALTY,
)


def get_depth_roi(depth_map, x1, y1, x2, y2, dw, dh, frame_shape):
    """按彩色图/深度图比例映射 bbox 到深度图 ROI。"""
    h, w = frame_shape[:2]
    sx, sy = dw / w, dh / h
    dx1 = max(0, min(int(x1 * sx), dw - 1))
    dy1 = max(0, min(int(y1 * sy), dh - 1))
    dx2 = max(0, min(int(x2 * sx), dw - 1))
    dy2 = max(0, min(int(y2 * sy), dh - 1))
    if dx2 <= dx1 or dy2 <= dy1:
        return None
    return depth_map[dy1:dy2, dx1:dx2]


def get_depth_stats_extended(depth_map, x1, y1, x2, y2, dw, dh, frame_shape):
    """返回 (median, var, valid_ratio, edge_count)。"""
    roi = get_depth_roi(depth_map, x1, y1, x2, y2, dw, dh, frame_shape)
    if roi is None or roi.size == 0:
        return 0, 0.0, 0.0, 0

    valid = roi[roi > 0]
    valid_ratio = len(valid) / roi.size
    if len(valid) < 4:
        return 0, 0.0, valid_ratio, 0

    med = float(np.median(valid))
    var = float(np.var(valid))
    edge_count = count_depth_edges(roi)
    return med, var, valid_ratio, edge_count


def count_depth_edges(depth_roi: np.ndarray) -> int:
    """统计深度梯度明显的像素数，用于判断真实物体/照片。"""
    if depth_roi is None or depth_roi.size == 0:
        return 0

    valid = depth_roi[depth_roi > 0]
    if len(valid) < 4:
        return 0

    vmin = float(np.min(valid))
    vmax = float(np.max(valid))
    if vmax <= vmin:
        return 0

    norm = ((depth_roi.astype(np.float32) - vmin) / (vmax - vmin) * 255.0)
    norm = np.clip(norm, 0, 255).astype(np.uint8)

    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    # 25.0 为归一化后的梯度阈值，经验值，可后续调整
    return int((mag > 25.0).sum())


def photo_soft_penalty(d: dict, var: float, valid_ratio: float, edge_count: int) -> bool:
    """照片/平面干扰软惩罚。返回 True 表示应丢弃。"""
    if var <= 0:
        return False

    likely_flat = (
        edge_count < PHOTO_DEPTH_EDGE_MIN
        and var < PHOTO_FLAT_VAR_MAX
        and valid_ratio > 0.8
    )
    if likely_flat:
        d['conf'] = float(d['conf']) * PHOTO_PENALTY
        if d['conf'] < PHOTO_DROP_CONF:
            return True
    return False


def count_depth_objects(depth_roi: np.ndarray) -> int:
    """在检测框内按深度连通域估计物体数量，处理堆叠/遮挡。"""
    if depth_roi is None or depth_roi.size == 0:
        return 1

    mask = (depth_roi > 0).astype(np.uint8)
    if mask.sum() < 4:
        return 1

    # 形态学闭运算补洞，避免同一物体被分成多块
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 按深度容差分 bin，再分别连通域，避免不同深度层被连成一块
    total_components = 0
    valid = depth_roi[depth_roi > 0]
    if len(valid) < 4:
        return 1

    vmin = float(np.min(valid))
    vmax = float(np.max(valid))
    if vmax - vmin <= DEPTH_CC_DEPTH_TOL:
        n, _ = cv2.connectedComponents(mask, connectivity=8)
        total_components = max(0, n - 1)
    else:
        # 以 DEPTH_CC_DEPTH_TOL 为步长分块统计
        start = int(vmin)
        end = int(vmax) + 1
        step = max(1, int(DEPTH_CC_DEPTH_TOL))
        for b in range(start, end, step):
            layer = ((depth_roi >= b) & (depth_roi < b + step)).astype(np.uint8)
            if layer.sum() < 4:
                continue
            layer = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, kernel)
            n, _ = cv2.connectedComponents(layer, connectivity=8)
            total_components += max(0, n - 1)

    roi_area = depth_roi.size
    # 过滤过小连通域
    if total_components <= 0:
        return 1

    min_area = roi_area * DEPTH_CC_MIN_AREA_RATIO
    # 简化：若连通域数量 >=1 且总面积足够，返回数量；否则返回1
    if total_components >= 1 and mask.sum() >= min_area:
        return max(1, total_components)
    return 1
