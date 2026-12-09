#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 深度处理 / ONNX 检测 / 多帧融合（依赖 numpy, cv2, onnxruntime）。"""
from __future__ import annotations

import struct
import time

import cv2
import numpy as np
import onnxruntime as ort

from config import CLASS_NAMES, NMS_IOU, ORT_PROVIDERS

# ======================= 深度 =======================
def load_depth(path: str):
    """读取 depth.raw：前4字节宽、再4字节高、随后 uint16 像素。"""
    with open(path, 'rb') as f:
        w = struct.unpack('i', f.read(4))[0]
        h = struct.unpack('i', f.read(4))[0]
        data = np.frombuffer(f.read(), dtype=np.uint16).reshape(h, w)
    return data, w, h


def get_depth_stats_enhanced(depth_map, x1, y1, x2, y2, dw, dh, frame_shape):
    """返回 (median, var, valid_ratio)。"""
    h, w = frame_shape[:2]
    sx, sy = dw / w, dh / h
    dx1 = max(0, min(int(x1 * sx), dw - 1))
    dy1 = max(0, min(int(y1 * sy), dh - 1))
    dx2 = max(0, min(int(x2 * sx), dw - 1))
    dy2 = max(0, min(int(y2 * sy), dh - 1))
    if dx2 <= dx1 or dy2 <= dy1:
        return 0, 0, 0.0
    roi = depth_map[dy1:dy2, dx1:dx2]
    valid = roi[roi > 0]
    valid_ratio = len(valid) / roi.size if roi.size > 0 else 0.0
    if len(valid) < 4:
        return 0, 0, valid_ratio
    return float(np.median(valid)), float(np.var(valid)), valid_ratio


# ======================= ONNX 检测器 =======================
class ONNXDetector:
    def __init__(self, model_path, conf_thres=0.25, iou_thres=NMS_IOU):
        print(f"正在加载模型: {model_path}")
        t0 = time.time()
        self.session = ort.InferenceSession(model_path, providers=ORT_PROVIDERS)
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        # warmup
        self.session.run(None, {self.input_name: np.zeros((1, 3, 640, 640), np.float32)})
        print(f"模型加载完成，用时 {time.time() - t0:.2f}s")

    def letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114)):
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw = (new_shape[1] - new_unpad[0]) / 2
        dh = (new_shape[0] - new_unpad[1]) / 2
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        return cv2.copyMakeBorder(img, top, bottom, left, right,
                                   cv2.BORDER_CONSTANT, value=color), (r, r), (dw, dh)

    def detect(self, img):
        padded, ratio, (dw, dh) = self.letterbox(img)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose((2, 0, 1)).astype(np.float32) / 255.0
        outputs = self.session.run(None, {self.input_name: blob[None]})[0]
        pred = np.transpose(outputs[0], (1, 0))
        boxes, scores = pred[:, :4], pred[:, 4:]
        max_scores = np.max(scores, axis=1)
        cls_ids = np.argmax(scores, axis=1)
        mask = max_scores >= self.conf_thres
        boxes, cls_ids, max_scores = boxes[mask], cls_ids[mask], max_scores[mask]
        xc = (boxes[:, 0] - dw) / ratio[0]
        yc = (boxes[:, 1] - dh) / ratio[1]
        w = boxes[:, 2] / ratio[0]
        h = boxes[:, 3] / ratio[1]
        x1, y1 = xc - w / 2, yc - h / 2
        x2, y2 = xc + w / 2, yc + h / 2
        x1 = np.clip(x1, 0, img.shape[1] - 1)
        y1 = np.clip(y1, 0, img.shape[0] - 1)
        x2 = np.clip(x2, 0, img.shape[1] - 1)
        y2 = np.clip(y2, 0, img.shape[0] - 1)
        dets = []
        for i in range(len(boxes)):
            class_id = int(cls_ids[i])
            class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
            dets.append({
                'bbox': [int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])],
                'conf': float(max_scores[i]),
                'class_id': class_id,
                'class': class_name,
            })
        if len(dets) > 1:
            bboxes = [d['bbox'] for d in dets]
            indices = cv2.dnn.NMSBoxes(bboxes, [d['conf'] for d in dets], self.conf_thres, self.iou_thres)
            if len(indices):
                idxs = indices.flatten() if isinstance(indices, np.ndarray) else [i for i in indices]
                dets = [dets[i] for i in idxs]
        return dets


# ======================= 多帧融合 =======================
def compute_iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter + 1e-6)


def fuse_detections_vote(all_dets_list, iou_thresh=0.4, depth_diff_thresh=200, min_hits=2):
    if not all_dets_list:
        return []
    all_dets = [d for frame_dets in all_dets_list for d in frame_dets]
    if not all_dets:
        return []
    all_dets.sort(key=lambda x: x['conf'], reverse=True)
    fused = []
    used = [False] * len(all_dets)
    for i in range(len(all_dets)):
        if used[i]:
            continue
        best = all_dets[i]
        same_instance = [best]
        for j in range(i + 1, len(all_dets)):
            if used[j]:
                continue
            det = all_dets[j]
            if det['class'] != best['class']:
                continue
            iou = compute_iou(best['bbox'], det['bbox'])
            if iou > iou_thresh:
                if 'depth' in best and 'depth' in det:
                    if abs(best['depth'] - det['depth']) < depth_diff_thresh:
                        same_instance.append(det)
                        used[j] = True
                else:
                    same_instance.append(det)
                    used[j] = True
        if len(same_instance) >= min_hits:
            class_counts = {}
            for d in same_instance:
                cls = d.get('refined_class', d['class'])
                class_counts[cls] = class_counts.get(cls, 0) + 1
            voted_class = max(
                class_counts.items(),
                key=lambda x: (x[1], next(d['conf'] for d in same_instance
                                         if d.get('refined_class', d['class']) == x[0])),
            )[0]
            avg_bbox = np.mean([d['bbox'] for d in same_instance], axis=0).astype(int)
            best_conf = max(d['conf'] for d in same_instance)
            fused.append({
                'bbox': avg_bbox.tolist(),
                'conf': best_conf,
                'class': voted_class,
                'depth': best.get('depth', 0),
            })
        used[i] = True
    return fused
