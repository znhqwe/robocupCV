#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 主流程：拍照→检测→深度过滤→OCR修正→融合→统计→输出。

入口：python3 main.py [--simulate] [--headless] [--round 1|2] ...
行为与 photo_detect(8.19_2.0).py 等价，仅做结构化与规则对齐。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from datetime import datetime

import cv2

from config import (
    CAPTURE_EXE, CAPTURE_RETRY, CATEGORY_MAP, CLASS_NAMES, COLOR_IMG,
    CONF_THRESH, DEBUG_IMG_DIR, DEPTH_DIFF_FUSION, DEPTH_MAX, DEPTH_MIN,
    DEPTH_RAW, DEPTH_VAR_BASE, DEPTH_VAR_SLOPE, EDGE_MARGIN, IOU_FUSION,
    MAX_BOX_AREA_RATIO, MAX_TIME_R1, MAX_TIME_R2, MIN_BOX_AREA_RATIO,
    MODEL_PATH, NMS_IOU, ORBBEC_LIB_PATH, PHOTO_PER_TABLE, RESULT_DIR, ROUND,
    ROTATE_TABLE_FUSION, ROTATE_TABLE_FRAMES, ROTATE_TABLE_GAP,
    ROTATE_TABLE_ID, ROTATE_WAIT_TIME, SMOOTH_CLASSES, SMOOTH_CONF_EXEMPT,
    SMOOTH_VAR_FIXED_THRESH, TEAM_NAME, TRANSPARENT_CLASSES, UNIT_NAME,
    USE_CLAHE, VALID_DEPTH_RATIO_MIN, VALID_DEPTH_RATIO_TRANSPARENT,
    VOTE_MIN_HITS,
)
from cv_core import (
    ONNXDetector, fuse_detections_vote, get_depth_stats_enhanced, load_depth,
)
from judge_client import JudgeClient
from ocr_refine import apply_refinements
from result_io import build_result_text, save_result_file


def filter_detections(dets, frame, depth_map, dw, dh, base_depth_var, debug=False):
    """边界/面积/深度比例/深度范围/方差 五段过滤；返回有效检测列表（原位写 depth/depth_var）。"""
    valid_dets = []
    for d in dets:
        x1, y1, x2, y2 = d['bbox']
        # 边界截断过滤
        if (x1 < EDGE_MARGIN or y1 < EDGE_MARGIN or
                x2 > frame.shape[1] - EDGE_MARGIN or y2 > frame.shape[0] - EDGE_MARGIN):
            continue
        # 面积过滤
        area_ratio = (x2 - x1) * (y2 - y1) / (frame.shape[0] * frame.shape[1])
        if area_ratio < MIN_BOX_AREA_RATIO or area_ratio > MAX_BOX_AREA_RATIO:
            continue
        med, var, valid_ratio = get_depth_stats_enhanced(
            depth_map, x1, y1, x2, y2, dw, dh, frame.shape)
        if debug:
            print(f"  [{d['class']}] conf={d['conf']:.2f} depth={med:.0f} "
                  f"var={var:.1f} valid_ratio={valid_ratio:.2f}")
        # 深度有效比例过滤（透明物体放宽）
        cls_lower = d['class'].lower()
        ratio_threshold = (VALID_DEPTH_RATIO_TRANSPARENT if cls_lower in TRANSPARENT_CLASSES
                           else VALID_DEPTH_RATIO_MIN)
        if valid_ratio < ratio_threshold:
            if debug:
                print(f"    -> 有效深度比例过低({valid_ratio:.2f} < {ratio_threshold})，丢弃")
            continue
        # 深度范围检查
        if med < DEPTH_MIN or med > DEPTH_MAX:
            if debug:
                print("    -> 深度范围过滤")
            continue
        # 方差过滤：光滑物体高置信度豁免，低置信度用固定低阈值
        if cls_lower in SMOOTH_CLASSES:
            if d['conf'] >= SMOOTH_CONF_EXEMPT:
                pass
            else:
                if 0 < var < SMOOTH_VAR_FIXED_THRESH:
                    if debug:
                        print(f"    -> 光滑物体方差过低({var:.1f} < {SMOOTH_VAR_FIXED_THRESH})，丢弃")
                    continue
        else:
            dynamic_var_thresh = base_depth_var + (med - DEPTH_MIN) / 100.0 * DEPTH_VAR_SLOPE
            if 0 < var < dynamic_var_thresh:
                if debug:
                    print(f"    -> 动态方差过滤 (thresh={dynamic_var_thresh:.1f})")
                continue
        d['depth'] = med
        d['depth_var'] = var
        valid_dets.append(d)
    return valid_dets


def draw_visualization(frame, dets, valid_dets, round_num, table, shot,
                       save_images, headless, exit_flag):
    vis = frame.copy()
    valid_set = set(id(d) for d in valid_dets)
    for d in dets:
        x1, y1, x2, y2 = d['bbox']
        valid = id(d) in valid_set
        color = (0, 255, 0) if valid else (0, 0, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{d.get('refined_class', d['class'])} {d['conf']:.2f}"
        if 'depth' in d:
            label += f" D:{d['depth']:.0f} V:{d.get('depth_var', 0):.0f}"
        cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    if save_images:
        ts = datetime.now().strftime("%H%M%S_%f")
        cv2.imwrite(os.path.join(DEBUG_IMG_DIR,
                                 f"R{round_num}_T{table}_S{shot + 1}_{ts}.jpg"), vis)
    if not headless:
        cv2.rectangle(vis, (10, 10), (110, 50), (0, 0, 255), -1)
        cv2.putText(vis, "EXIT", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Recognition", vis)
        if cv2.waitKey(1000) & 0xFF == ord('q'):
            exit_flag[0] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulate', action='store_true', help='模拟裁判盒')
    parser.add_argument('--headless', action='store_true', help='无头模式')
    parser.add_argument('--round', type=int, default=ROUND)
    parser.add_argument('--conf', type=float, default=CONF_THRESH)
    parser.add_argument('--depth-var-thresh', type=float, default=DEPTH_VAR_BASE)
    parser.add_argument('--save-images', action='store_true')
    parser.add_argument('--enable-fusion', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--use-clahe', action='store_true')
    args = parser.parse_args()

    simulate = args.simulate
    headless = args.headless or (os.environ.get('DISPLAY') is None)
    round_num = args.round
    conf_thres = args.conf
    base_depth_var = args.depth_var_thresh
    save_images = args.save_images
    enable_fusion = args.enable_fusion
    debug = args.debug
    use_clahe = args.use_clahe or USE_CLAHE

    max_time = MAX_TIME_R1 if round_num == 1 else MAX_TIME_R2

    team_id = f"{UNIT_NAME}{TEAM_NAME}"
    print(f"队伍: {team_id}  轮次: {round_num}{' 模拟' if simulate else ''}")

    # 1. 裁判盒连接 + 发开始信号（尽早，避免 3s 超时扣分）
    judge = JudgeClient(simulate=simulate, team_id=team_id)
    if not judge.connect():
        if not simulate:
            print("将以离线模式继续")
    judge.send_team_id()

    # 2. 模型加载
    if not os.path.exists(MODEL_PATH):
        print(f"模型 {MODEL_PATH} 不存在")
        judge.close()
        return
    detector = ONNXDetector(MODEL_PATH, conf_thres=conf_thres, iou_thres=NMS_IOU)
    print(f"模型已加载: {len(CLASS_NAMES)} 类")

    os.makedirs(RESULT_DIR, exist_ok=True)
    if save_images:
        os.makedirs(DEBUG_IMG_DIR, exist_ok=True)

    # 3. 相机环境
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ORBBEC_LIB_PATH}:{os.environ.get('LD_LIBRARY_PATH', '')}"

    tables = [1] if round_num == 1 else [1, 2, 3]
    detailed_counter = {}

    # 4. GUI / 强制退出按钮
    if not headless:
        cv2.namedWindow("Recognition", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Recognition", 800, 600)
        exit_flag = [False]

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and 10 < x < 110 and 10 < y < 50:
                exit_flag[0] = True

        cv2.setMouseCallback("Recognition", on_mouse)
    else:
        exit_flag = [False]

    start_time = time.time()

    try:
        for idx, table in enumerate(tables):
            if exit_flag[0] or (time.time() - start_time) > max_time:
                break
            if round_num == 2 and idx > 0:
                print(f"\n云台转向桌台 {table} ...")
                judge.send_rotate()
                time.sleep(ROTATE_WAIT_TIME)

            print(f"\n=== 桌台 {table} ===")

            is_rotating_table = (round_num == 2 and table == ROTATE_TABLE_ID)
            if is_rotating_table:
                shots_to_take = ROTATE_TABLE_FRAMES
                fusion_enabled = ROTATE_TABLE_FUSION
                inter_frame_gap = ROTATE_TABLE_GAP
            else:
                shots_to_take = PHOTO_PER_TABLE
                fusion_enabled = enable_fusion
                inter_frame_gap = 0.0

            table_frames_dets = []

            for shot in range(shots_to_take):
                if exit_flag[0]:
                    break
                # 拍照（带重试）
                photo_ok = False
                for _attempt in range(CAPTURE_RETRY):
                    try:
                        subprocess.run([CAPTURE_EXE], env=env, check=True,
                                       stderr=subprocess.DEVNULL, timeout=15)
                        photo_ok = True
                        break
                    except (subprocess.SubprocessError, OSError):
                        time.sleep(0.5)
                if not photo_ok:
                    print("拍照失败，跳过本次")
                    continue

                frame = cv2.imread(COLOR_IMG)
                if frame is None:
                    continue
                depth_map, dw, dh = load_depth(DEPTH_RAW)

                # 可选：自适应光照
                if use_clahe:
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    l_enh = clahe.apply(l)
                    frame = cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)

                dets = detector.detect(frame)
                valid_dets = filter_detections(
                    dets, frame, depth_map, dw, dh, base_depth_var, debug)

                # OCR修正
                for d in valid_dets:
                    apply_refinements(d, frame)

                if fusion_enabled:
                    table_frames_dets.append(valid_dets)
                else:
                    for d in valid_dets:
                        item_id = CATEGORY_MAP.get(d['refined_class'], 'W000')
                        detailed_counter[(item_id, table)] = \
                            detailed_counter.get((item_id, table), 0) + 1

                # 可视化
                if not headless or save_images:
                    draw_visualization(frame, dets, valid_dets, round_num, table, shot,
                                       save_images, headless, exit_flag)

                if fusion_enabled and inter_frame_gap > 0 and shot < shots_to_take - 1:
                    time.sleep(inter_frame_gap)

            # 多帧融合后统计
            if fusion_enabled and table_frames_dets:
                fused = fuse_detections_vote(
                    table_frames_dets, IOU_FUSION, DEPTH_DIFF_FUSION, VOTE_MIN_HITS)
                print(f"  融合后实例数: {len(fused)}")
                for d in fused:
                    cls_name = d.get('refined_class', d['class'])
                    item_id = CATEGORY_MAP.get(cls_name, 'W000')
                    detailed_counter[(item_id, table)] = \
                        detailed_counter.get((item_id, table), 0) + 1

    except Exception as e:
        print(f"\n运行异常: {e}，紧急保存当前结果...")
    finally:
        cv2.destroyAllWindows()
        result_content = build_result_text(detailed_counter)
        result_path = save_result_file(round_num, result_content)
        print(f"\n结果已保存: {result_path}")
        print(result_content)
        try:
            judge.send_result_file(result_content)
        except (OSError, RuntimeError) as e:
            print(f"裁判盒发送失败: {e}")
        finally:
            judge.close()
        print("比赛程序退出")


if __name__ == "__main__":
    main()
