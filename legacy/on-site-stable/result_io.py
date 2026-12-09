#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 结果文本与结果文件 IO（纯 stdlib）。

行分隔符统一为 \\n（与裁判盒测试过的 judgecomm 参考实现一致）。
文件名：单位-队名-Rx.txt（短横线，规则要求）。
"""
from __future__ import annotations

import os

from config import RESULT_DIR, TEAM_NAME, UNIT_NAME


def build_result_text(counter: dict) -> str:
    """counter: {(item_id, table): num} -> 'START\\nGoal_ID=..;Num=..;Table=..\\n...\\nEND'。"""
    lines = ["START"]
    for (item_id, table), num in sorted(counter.items()):
        lines.append(f"Goal_ID={item_id};Num={num};Table={table}")
    lines.append("END")
    return "\n".join(lines)


def result_filename(round_num: int) -> str:
    """单位-队名-Rx.txt（短横线，规则要求）。"""
    return f"{UNIT_NAME}-{TEAM_NAME}-R{round_num}.txt"


def save_result_file(round_num: int, content: str) -> str:
    """写入结果文件，返回路径。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    path = os.path.join(RESULT_DIR, result_filename(round_num))
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return path
