#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 未知物文字区域检测 + OCR。

仅依赖 cv2/numpy/pytesseract。用 MSER 检测文字候选区域，Tesseract OCR 命中关键词后输出 W001-W004。
与已有检测框做 IoU 去重，避免重复计数。
"""
from __future__ import annotations

import cv2
import numpy as np

from config import UNKNOWN_KEYWORDS
from ocr_refine import ocr_recognize


def _iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter + 1e-6)


def detect_text_regions(frame: np.ndarray):
    """用 MSER 检测文字候选区域，返回 bbox 列表 [x1,y1,x2,y2]。"""
    if frame is None or frame.size == 0:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    min_area = max(50, h * w * 0.0002)
    max_area = h * w * 0.2

    regions = []
    try:
        mser = cv2.MSER_create()
        msers, _ = mser.detectRegions(gray)
    except Exception:
        msers = []

    for pts in msers:
        pts = np.asarray(pts)
        if pts.size < 4:
            continue
        x, y, bw, bh = cv2.boundingRect(pts.reshape(-1, 1, 2))
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        if bh < 8 or bw < 4:
            continue
        if bh > h * 0.5 or bw > w * 0.9:
            continue
        aspect = bw / max(1, bh)
        if aspect < 0.1 or aspect > 10:
            continue
        regions.append([x, y, x + bw, y + bh])

    # 合并高度接近且水平相邻的框，减少文字被切碎
    merged = []
    for box in sorted(regions, key=lambda b: (b[1], b[0])):
        if not merged:
            merged.append(box)
            continue
        last = merged[-1]
        y_overlap = min(box[3], last[3]) - max(box[1], last[1])
        if y_overlap > 0.3 * min(box[3] - box[1], last[3] - last[1]) and \
           box[0] <= last[2] + 10:
            last[2] = max(last[2], box[2])
            last[3] = max(last[3], box[3])
        else:
            merged.append(box)

    return merged


def ocr_unknown_from_text_regions(frame: np.ndarray, existing_dets, iou_thresh: float = 0.1):
    """对文字候选区域 OCR，返回未重复的未知物 ID 列表。"""
    result = []
    seen = set()

    for box in detect_text_regions(frame):
        # 与已有检测框去重
        overlap = False
        for d in existing_dets:
            if _iou(box, d['bbox']) > iou_thresh:
                overlap = True
                break
        if overlap:
            continue

        x1, y1, x2, y2 = box
        roi = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None
        if roi is None or roi.size == 0:
            continue

        txt = ocr_recognize(roi)
        if not txt:
            continue

        for keyword, wid in UNKNOWN_KEYWORDS.items():
            if keyword in txt and wid not in seen:
                seen.add(wid)
                result.append(wid)

    return result
