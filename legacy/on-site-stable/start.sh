#!/bin/bash
# RoboCup 3D 识别 一键启动
# 规则：命令行启动不得附加任何参数，否则零分 —— 故不透传 $@
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/home/HwHiAiUser/OrbbecSDK/build_full/install/lib:${LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
exec python3 main.py
