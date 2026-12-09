#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 全局配置与类别映射（纯 stdlib，可在任意 Python 导入）。

部署：Python 3.9 + onnxruntime 1.19.2 + opencv 4.10.0 + pytesseract 0.3.13。
"""
from __future__ import annotations

import os

# ======================= 队伍 / 轮次 =======================
UNIT_NAME = "ZJKJXY"            # 报名单位英文缩写
TEAM_NAME = "HuaDaJi"           # 队伍英文缩写
ROUND = 1                       # 比赛轮次（1 或 2）

# ======================= 计时（最新计分参数） =======================
# 3D 识别第一轮 MinTime=30s  MaxTime=75s  minProp=0.3
# 3D 识别第二轮 MinTime=75s  MaxTime=170s minProp=0.3
MAX_TIME_R1 = 75                # 一轮最大识别时间(秒)
MAX_TIME_R2 = 170               # 二轮最大识别时间(秒)
PHOTO_PER_TABLE = 3             # 非旋转台每桌拍照张数
STATIC_FRAME_GAP = 0.2          # 非旋转台帧间隔(秒)

# ======================= 裁判盒 TCP =======================
JUDGE_IP = "192.168.1.88"       # 裁判盒 IP（计分说明默认值，现场确认）
JUDGE_PORT = 6666

# ======================= 路径（收敛硬编码） =======================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(PROJECT_ROOT, "result")
DEBUG_IMG_DIR = os.path.join(PROJECT_ROOT, "debug_frames")
CLASSES_FILE = os.path.join(PROJECT_ROOT, "classes.txt")

# 模型：优先内存盘，回退工程目录
_SHM_MODEL = "/dev/shm/best.onnx"
MODEL_PATH = _SHM_MODEL if os.path.exists(_SHM_MODEL) else os.path.join(PROJECT_ROOT, "best.onnx")

# 相机采集
CAPTURE_EXE = os.path.join(PROJECT_ROOT, "capture_one")
COLOR_IMG = os.path.join(PROJECT_ROOT, "color.jpg")
DEPTH_RAW = os.path.join(PROJECT_ROOT, "depth.raw")
ORBBEC_LIB_PATH = "/home/HwHiAiUser/OrbbecSDK/build_full/install/lib"

# ======================= 检测阈值 =======================
CONF_THRESH = 0.25
NMS_IOU = 0.5
DEPTH_MIN = 300                 # 深度有效范围(mm)
DEPTH_MAX = 3000

# 深度过滤参数
DEPTH_VAR_BASE = 500            # 基础方差阈值
DEPTH_VAR_SLOPE = 2.0           # 每100mm深度增加方差量
VALID_DEPTH_RATIO_MIN = 0.2       # 普通物体有效深度比例阈值
VALID_DEPTH_RATIO_TRANSPARENT = 0.02  # 透明物体放宽比例
EDGE_MARGIN = 5                 # 边界截断过滤
MIN_BOX_AREA_RATIO = 0.0005
MAX_BOX_AREA_RATIO = 0.6

# 多帧融合通用参数
FUSION_NUM = 3
FUSION_GAP = 0.4
IOU_FUSION = 0.4
DEPTH_DIFF_FUSION = 200
VOTE_MIN_HITS = 2

# 旋转台专用参数
ROTATE_TABLE_ID = 3             # 旋转台桌号（现场修改 1/2/3）
ROTATE_TABLE_FRAMES = 10        # 旋转台连拍帧数
ROTATE_TABLE_GAP = 0.6          # 帧间隔(秒)
ROTATE_TABLE_FUSION = True

# 云台转动等待时间(秒)：舵机每度35ms，最大180°=6.3s，加余量6.5s
ROTATE_WAIT_TIME = 6.5

# ======================= 可选策略开关 =======================
ENABLE_ADAPTIVE_EXPOSURE = True        # 自适应曝光/亮度处理，替代 CLAHE
ENABLE_HUNGARIAN_MATCHING = True       # 匈牙利匹配多帧融合；False 回退原贪心融合
ENABLE_DEPTH_CONNECTED_COMPONENTS = True  # 深度连通域分割，处理遮挡/堆叠
ENABLE_UNKNOWN_TEXT_DETECTION = True   # 未知物文字区域检测 + OCR
ENABLE_PHOTO_DEPTH_EDGE_FILTER = True  # 照片干扰深度边缘数过滤

# 匈牙利匹配参数
MATCH_IOU_WEIGHT = 1.0
MATCH_CENTER_WEIGHT = 0.5
MATCH_SIZE_WEIGHT = 0.5
MATCH_DEPTH_WEIGHT = 0.5
MATCH_COST_THRESHOLD = 1.2            # 匹配代价大于该值则不关联
MATCH_DEPTH_DIFF_MAX = 200            # 深度差大于该值则不关联

# 深度连通域参数
DEPTH_CC_MIN_AREA_RATIO = 0.05         # 连通域面积占 ROI 面积最小比例
DEPTH_CC_DEPTH_TOL = 30                # 同一连通域深度容差(mm)

# 照片干扰过滤参数
PHOTO_DEPTH_EDGE_MIN = 2               # 深度边缘数低于该值视为可能照片
PHOTO_FLAT_VAR_MAX = 10                # 深度方差低于该值视为可能平面
PHOTO_PENALTY = 0.85                   # 照片/平面软惩罚置信度乘数
PHOTO_DROP_CONF = 0.08                 # 软惩罚后低于该值则丢弃

# ======================= OCR / 未知物品 =======================
# W001 历史类书籍 / W002 英语类课本 / W003 音乐类课本 / W004 物理类课本
# 瓜子=CB002（比赛文件表3）：模型漏检/误判为未映射类时，靠包装"瓜子"文字 OCR 兜底，补 CV 识别短板
UNKNOWN_KEYWORDS = {
    "历史": "W001",
    "英语": "W002",
    "音乐": "W003",
    "物理": "W004",
    "瓜子": "CB002",
}

USE_CLAHE = False               # 自适应光照（默认关闭，已被自适应曝光替代）
CAPTURE_RETRY = 2

# 瓜子/薯片 OCR 关键词
SNACKS_KEYWORDS = {
    "瓜子": "CB002",
    "薯片": "CB004",
    "薯条": "CB004",
    "膨化": "CB004",
}

# 光滑/透明物体类别
SMOOTH_CLASSES = {
    'water', 'water_bottle', 'canned_drink', 'canned_beverage',
    'beverage', 'bottled_drink', 'milk',
}
TRANSPARENT_CLASSES = {'water', 'water_bottle'}
SMOOTH_VAR_FIXED_THRESH = 50
SMOOTH_CONF_EXEMPT = 0.85

# ONNX Runtime（OrangePi Ascend NPU 可改 ['CANNExecutionProvider']）
ORT_PROVIDERS = ['CPUExecutionProvider']

# ======================= 类别加载与映射 =======================
_BUILTIN_CLASSES = [
    'apple', 'banana', 'brush', 'peach', 'pear', 'sunflower seeds',
    'chocolate', 'sausage', 'water', 'beverage', 'canned_drink', 'chips',
    'cup', 'Headphones', 'hanger', 'milk',
]

# 预设：模型类名 -> 物品 ID（小写匹配）
_PRESET_RAW = {
    'apple': 'CD002', 'banana': 'CD003', 'peach': 'CD001', 'pear': 'CD004',
    'brush': 'CA001', 'headphones': 'CA002', 'headset': 'CA002',
    'cup': 'CA003', 'hanger': 'CA004',
    'chocolate': 'CB001', 'sunflower seeds': 'CB002', 'seeds': 'CB002',
    'sausage': 'CB003', 'chips': 'CB004',
    'canned_drink': 'CC001', 'canned_beverage': 'CC001',
    'beverage': 'CC002', 'bottled_drink': 'CC002',
    'milk': 'CC003', 'water': 'CC004', 'water_bottle': 'CC004',
    'unknown': 'W000',
}
_PRESET = {k.lower(): v for k, v in _PRESET_RAW.items()}

# COCO 干扰类（若模型含则一律落未知 W000）
_COCO_NOISE = ['handbag', 'suitcase', 'frisbee', 'sports ball',
               'baseball bat', 'baseball glove', 'skateboard']


def load_classes(file_path: str) -> list:
    """读取 classes.txt；不存在则用内置列表。"""
    if not os.path.exists(file_path):
        print(f"[警告] 类别文件 {file_path} 不存在，使用内置列表")
        return list(_BUILTIN_CLASSES)
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def build_category_map() -> tuple:
    """根据 classes.txt 与预设构建 (CLASS_NAMES, CATEGORY_MAP)。"""
    names = load_classes(CLASSES_FILE)
    mapping = {}
    for name in names:
        mapping[name] = _PRESET.get(name.lower(), 'W000')
    # W001-W004 与 CB002 自映射（来自 UNKNOWN_KEYWORDS.values()）
    for wid in UNKNOWN_KEYWORDS.values():
        mapping[wid] = wid
    for k in _COCO_NOISE:
        if k in names:
            mapping[k] = 'W000'
    return names, mapping


CLASS_NAMES, CATEGORY_MAP = build_category_map()
