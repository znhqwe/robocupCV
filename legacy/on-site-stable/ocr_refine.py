#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — OCR 引擎与类别修正（依赖 cv2, pytesseract, numpy）。

Tesseract 单路径（运行环境未含 easyocr）。导入期仅校验 pytesseract 是否安装；
tesseract 二进制缺失在运行期降级为返回空串，不致命。
部署前置：装 tesseract 系统二进制 + chi_sim traineddata，否则 OCR 兜底（瓜子/W001-W004）失效落 W000。
"""
from __future__ import annotations

import cv2
import numpy as np

try:
    import pytesseract
except ImportError as e:  # pragma: no cover - 部署期错误
    raise RuntimeError(
        "未安装 pytesseract，请 pip install pytesseract==0.3.13 "
        "并安装 tesseract 系统二进制与 chi_sim traineddata"
    ) from e

from config import CATEGORY_MAP, UNKNOWN_KEYWORDS

OCR_ENGINE = 'tesseract'


def ocr_preprocess(roi, use_upper_half=True):
    if roi is None or roi.size == 0:
        return None
    if use_upper_half:
        h = roi.shape[0]
        roi = roi[:int(h * 0.7), :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 1)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr_recognize(roi):
    """对 ROI 做 OCR，返回小写文本；任何错误降级为空串。"""
    if roi is None or roi.size == 0:
        return ""
    processed = ocr_preprocess(roi)
    if processed is None:
        return ""
    try:
        return pytesseract.image_to_string(
            processed, lang='chi_sim+eng', config='--psm 7'
        ).strip().lower()
    except Exception:
        return ""


def refine_class_ocr(det, roi):
    """饮料细分：OCR 命中关键词则覆盖为更细类名。"""
    cls_name = det['class']
    if cls_name.lower() not in ('canned_drink', 'canned_beverage', 'beverage',
                                 'bottled_drink', 'water', 'water_bottle', 'milk'):
        return cls_name
    drink_map = {
        'canned_beverage': ["can", "coke", "soda", "tin", "cola"],
        'bottled_drink': ["bottle", "drink", "juice", "pepsi", "sprite"],
        'water_bottle': ["water", "mineral", "spring", "pure", "aqua"],
        'milk': ["milk", "dairy", "牛奶", "纯牛奶"],
    }
    txt = ocr_recognize(roi)
    for drink, keys in drink_map.items():
        if any(k in txt for k in keys):
            return drink
    return cls_name


def refine_unknown(cls_name, roi):
    """未知物/瓜子兜底：cls_name 已是合法物码则跳过 OCR；否则 OCR 命中关键词即返回对应码。

    瓜子=CB002：模型把瓜子误判为未映射类时，靠包装"瓜子"文字 OCR 纠正，补 CV 识别短板。
    """
    if cls_name in CATEGORY_MAP.values():
        return cls_name
    txt = ocr_recognize(roi)
    for keyword, wid in UNKNOWN_KEYWORDS.items():
        if keyword in txt:
            return wid
    return cls_name


def apply_refinements(det, frame):
    x1, y1, x2, y2 = det['bbox']
    roi = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None
    cls = det['class']
    cls = refine_class_ocr(det, roi)
    cls = refine_unknown(cls, roi)
    det['refined_class'] = cls
    return cls
