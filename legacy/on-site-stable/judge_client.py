#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robocupCV — 裁判盒 TCP 客户端（纯 stdlib）。

协议：struct.pack(">ii", data_type, length) + data
  DataType0 = 队伍ID（启动即发，触发开始计时）
  DataType1 = 结果文件内容
  DataType3 = 云台旋转信号（"0000"）

所有对外方法返回 bool；_send 失败自动重连（借鉴 judgecomm）。
注意：不复用 tcp通讯实验性实现/judgecomm.py（其用了 3.10+ 的 socket.socket | None）。
"""
from __future__ import annotations

import socket
import struct
import time
from typing import Optional

from config import JUDGE_IP, JUDGE_PORT


class JudgeClient:
    def __init__(self, simulate: bool = False, team_id: str = ""):
        self.simulate = simulate
        self.team_id = team_id
        self.sock: Optional[socket.socket] = None

    def connect(self) -> bool:
        if self.simulate:
            print("[模拟] 裁判盒已连接")
            return True
        for attempt in range(3):
            try:
                if self.sock:
                    self.sock.close()
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(5.0)
                self.sock.connect((JUDGE_IP, JUDGE_PORT))
                print(f"裁判盒连接成功 {JUDGE_IP}:{JUDGE_PORT}")
                return True
            except (socket.error, OSError):
                self.sock = None
                if attempt < 2:
                    time.sleep(2)
        print(f"[Judge] 无法连接裁判盒 {JUDGE_IP}:{JUDGE_PORT}")
        return False

    def send_team_id(self) -> bool:
        if not self.team_id:
            return False
        return self._send(0, self.team_id.encode())

    def send_rotate(self) -> bool:
        return self._send(3, b"0000")

    def send_result_file(self, content: str) -> bool:
        return self._send(1, content.encode('utf-8'))

    def close(self) -> None:
        if self.simulate:
            print("[模拟] 断开连接")
            return
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _send(self, data_type: int, data: bytes) -> bool:
        if self.simulate:
            print(f"[模拟] DataType {data_type}, len={len(data)}")
            return True
        for _ in range(3):
            try:
                if self.sock is None and not self.connect():
                    continue
                self.sock.sendall(struct.pack(">ii", data_type, len(data)) + data)
                return True
            except (socket.error, BrokenPipeError, OSError):
                self.sock = None
                time.sleep(2)
        print("[Judge] 发送彻底失败")
        return False
