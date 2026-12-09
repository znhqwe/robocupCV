#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 自适应曝光/亮度处理（替代 CLAHE）。

仅依赖 cv2/numpy。根据图像整体亮度自动选择 gamma：
- 偏亮/过曝：gamma > 1，压高光；
- 偏暗：gamma < 1，提亮；
- 正常：不变。
"""
from __future__ import annotations

import cv2
import numpy as np

from config import ENABLE_ADAPTIVE_EXPOSURE, USE_CLAHE


def _gamma_table(gamma: float) -> np.ndarray:
    return np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)]
    ).astype(np.uint8)


def adaptive_exposure_adjust(frame: np.ndarray) -> np.ndarray:
    """根据亮度均值做 gamma 校正，缓解过曝/欠曝。"""
    if frame is None or frame.size == 0:
        return frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(gray.mean())

    if mean_brightness > 150:
        gamma = 1.15          # 偏亮，压高光
    elif mean_brightness > 120:
        gamma = 1.08
    elif mean_brightness < 80:
        gamma = 0.88          # 偏暗，提亮
    elif mean_brightness < 110:
        gamma = 0.95
    else:
        return frame

    return cv2.LUT(frame, _gamma_table(gamma))


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """原 CLAHE 逻辑，保留作为回退。"""
    if frame is None or frame.size == 0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def apply_preprocessing(frame: np.ndarray) -> np.ndarray:
    """统一入口：默认自适应曝光；关闭时可选 CLAHE；否则原图直出。"""
    if ENABLE_ADAPTIVE_EXPOSURE:
        return adaptive_exposure_adjust(frame)
    if USE_CLAHE:
        return apply_clahe(frame)
    return frame
