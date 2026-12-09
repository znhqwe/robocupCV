# robocupCV — RoboCup 先进视觉 3D 识别系统

中国机器人大赛 / RoboCup 机器人世界杯中国赛「先进视觉」赛项 3D 目标识别参赛代码。

基于 **Orange Pi AIpro（昇腾，16G）+ Orbbec Astra Pro Plus 深度相机**，完成「彩色图 + 深度图同步采集 → YOLOv8 ONNX 检测 → 深度过滤 → OCR 修正 → 多帧融合 → 结果统计 → 裁判盒 TCP 通信」的完整闭环，可在比赛现场一键运行。

> 本仓库主分支为**结构化重构版（robocupCV_exp）**，模块齐全、策略可配置；比赛现场使用的简化稳定版见 [`legacy/on-site-stable/`](legacy/on-site-stable/)。

---

## 1. 功能特性

- **彩色 + 深度同步采集**：`capture_one` 基于 Orbbec SDK 分别取彩色帧与深度帧，落盘 `color.jpg` / `depth.raw`（USB2.0 下两路 Pipeline 分开打开）。
- **YOLOv8 ONNX 检测**：`cv_core.py` 内置 letterbox 预处理、输出解码、NMS，CPU Execution Provider（可切换昇腾 CANN）。
- **深度过滤**：
  - 动态桌面深度估计与深度范围 / 有效比例过滤；
  - 边界截断、检测框面积比例过滤；
  - 方差软惩罚（光滑 / 透明物体高置信度豁免，避免误杀）；
  - 深度连通域分割，估计一个框内的物体数量，处理遮挡 / 堆叠；
  - 基于深度边缘数与方差的「照片 / 平面干扰」过滤。
- **多帧融合去重**：
  - 贪心 IoU + 深度差投票融合（`fuse_detections_vote`，默认回退方案）；
  - 类无关匈牙利匹配（`fuse_detections_hungarian`，综合 IoU / 中心距离 / 尺寸 / 深度代价，纯 numpy 实现，不依赖 scipy）；
  - 融合为空时自动回退，并用检测数最多的帧保底，避免输出全 0。
- **OCR 文字修正**（`ocr_refine.py` / `text_detect.py`）：
  - 瓜子 / 薯片等包装文字纠正（`CB002` / `CB004`）；
  - MSER 文字区域检测 + Tesseract OCR，对模型漏框的未知物（历史 / 英语 / 音乐 / 物理课本）输出 `W001`–`W004`，并与已有检测框 IoU 去重。
- **图像预处理**：自适应 gamma 曝光（偏亮压高光、偏暗提亮），保留 CLAHE 作为回退。
- **裁判盒 TCP 通信**（`judge_client.py`）：大端序协议，DataType 0 / 1 / 3，连接失败自动重连、失败进入离线模式。
- **崩溃保护**：主流程 `try/finally`，异常时仍紧急保存并发送当前结果。
- **全参数集中配置**：队伍信息、轮次、裁判盒地址、深度阈值、融合 / 旋转台参数、策略开关均在 `config.py`。

---

## 2. 硬件与软件环境

| 项目 | 配置 |
| --- | --- |
| 主控 | Orange Pi AIpro（昇腾 Ascend，16G RAM） |
| 相机 | Orbbec Astra Pro Plus（彩色 + 深度，USB2.0 连接） |
| 系统 | Ubuntu 22.04（aarch64） |
| Python | 3.9 |
| 推理 | onnxruntime 1.19.2（CPU；昇腾 NPU 可改 `CANNExecutionProvider`） |
| 视觉 | opencv-python 4.10.0、numpy |
| OCR | pytesseract 0.3.13 + tesseract-ocr + `chi_sim` 语言包 |
| 相机 SDK | OrbbecSDK（`/home/HwHiAiUser/OrbbecSDK/build_full/install/lib`） |

---

## 3. 目录结构

```
robocupCV/
├── main.py              # 主流程：拍照→检测→过滤→OCR→融合→统计→输出/通信
├── config.py            # 全局配置、阈值、策略开关、类别→物品ID映射
├── cv_core.py           # 深度读取、ONNX 检测器、贪心投票融合
├── depth_seg.py         # 深度 ROI 统计、连通域计数、照片干扰过滤
├── fusion.py            # 类无关匈牙利匹配多帧融合（纯 numpy）
├── image_enhance.py     # 自适应曝光 / CLAHE
├── ocr_refine.py        # 框内 OCR 类别修正（瓜子/薯片/未知物）
├── text_detect.py       # MSER 文字区域检测 + OCR 兜底
├── judge_client.py      # 裁判盒 TCP 客户端（DataType 0/1/3）
├── result_io.py         # 结果文本拼装与结果文件写入
├── start.sh             # 一键启动脚本（比赛现场不带参数启动）
├── classes.txt          # 模型类别名（每行一个，顺序与模型输出一致）
├── capture_one.cpp      # 相机采集程序 C++ 源码（编译为 capture_one）
├── requirements.txt     # Python 依赖
├── CHANGELOG.md         # 重构变更清单
├── .gitignore
└── legacy/
    └── on-site-stable/  # 比赛现场简化稳定版（8/22 版本，独立可运行）
```

> `best.onnx`（模型）、`capture_one`（编译后的采集二进制）、`color.jpg`、`depth.raw`、`result/`、`debug_frames/` 均不入库，需自行准备 / 运行时生成（见下）。

---

## 4. 快速开始

### 4.1 安装依赖

```bash
pip install -r requirements.txt
sudo apt install tesseract-ocr tesseract-ocr-chi-sim
```

### 4.2 准备模型与类别

1. 将训练好的 YOLOv8 ONNX 模型命名为 `best.onnx` 放在项目根目录；
2. 确认 `classes.txt` 每行一个类别名，且顺序与模型输出一致；
3. （可选）复制到内存盘加速加载：

```bash
cp best.onnx /dev/shm/
cp classes.txt /dev/shm/
```

`config.py` 会优先使用 `/dev/shm/best.onnx`，不存在时回退到项目根目录。

### 4.3 编译相机采集程序

`capture_one.cpp` 依赖 OrbbecSDK 与 OpenCV，在香橙派上编译：

```bash
g++ -std=c++17 capture_one.cpp -o capture_one \
  -I/home/HwHiAiUser/OrbbecSDK/build_full/install/include \
  -L/home/HwHiAiUser/OrbbecSDK/build_full/install/lib \
  -lOrbbecSDK -lopencv_core -lopencv_imgcodecs -lopencv_imgproc
chmod +x capture_one
```

> 具体链接库名 / 头文件路径以本机 OrbbecSDK 安装结构为准；`capture_one` 运行时会在当前目录生成 `color.jpg` 与 `depth.raw`。

### 4.4 修改配置

编辑 `config.py`，至少确认：

- `UNIT_NAME` / `TEAM_NAME`：报名单位与队伍英文缩写（结果文件名用）；
- `ROUND`：当前轮次（`1` 或 `2`）；
- `JUDGE_IP` / `JUDGE_PORT`：裁判盒地址（现场确认，默认 `192.168.1.88:6666`）；
- `ROTATE_TABLE_ID`：旋转台桌号（1/2/3）；
- 各策略开关与阈值（见第 7 节）。

### 4.5 运行

```bash
# 离线调试（不连裁判盒、无界面也可跑）
python3 main.py --simulate --headless --debug

# 正式比赛：直接运行，或使用一键脚本（脚本不透传参数，避免现场带参被判零分）
./start.sh
# 等价于：python3 main.py
```

常用命令行参数：

| 参数 | 说明 |
| --- | --- |
| `--simulate` | 模拟裁判盒，不建立真实 TCP 连接 |
| `--headless` | 无 GUI 模式（无显示器时自动开启） |
| `--round 1\|2` | 覆盖 `config.py` 中的轮次 |
| `--conf 0.25` | 覆盖检测置信度阈值 |
| `--depth-var-thresh 500` | 覆盖基础深度方差阈值 |
| `--save-images` | 保存带框可视化图到 `debug_frames/` |
| `--debug` | 打印每个检测框的深度 / 方差 / 有效比例等调试信息 |
| `--use-clahe` | 启用 CLAHE（默认使用自适应曝光） |

---

## 5. 裁判盒通信协议

- TCP 长连接，端口 `6666`，**大端序**；
- 帧格式：`struct.pack(">ii", data_type, length) + payload`；

| DataType | 方向 | 载荷 | 含义 |
| --- | --- | --- | --- |
| 0 | 程序 → 裁判盒 | 队伍 ID 字符串，如 `ZJKJXYHuaDaJi` | 启动即发送，触发开始计时 |
| 1 | 程序 → 裁判盒 | 结果文件全文（UTF-8） | 发送识别结果，停止计时 |
| 3 | 程序 → 裁判盒 | `0000` | 通知云台旋转到下一桌 |

连接失败会重试 3 次；仍失败则进入离线模式继续识别，结果照常落盘，不影响本地输出。

---

## 6. 结果文件格式

结果写入 `result/<UNIT_NAME>-<TEAM_NAME>-R<轮次>.txt`，行分隔符为 `\n`：

```text
START
Goal_ID=CA001;Num=2;Table=1
Goal_ID=W001;Num=1;Table=3
END
```

- `Goal_ID`：物品编号（类别 → 编号映射见 `config.py` 的 `_PRESET_RAW`）；
- `Num`：该桌该物品数量（深度连通域可对堆叠 / 遮挡计数）；
- `Table`：桌号。

类别映射示例：水果 `CD001–CD004`、文具 / 电器 `CA001–CA004`、食品 `CB001–CB004`、饮料 `CC001–CC004`、未知物 `W000` / 书籍 `W001–W004`。

---

## 7. 关键配置与策略开关

所有开关集中在 `config.py`，默认值为现场调参后的推荐值，可逐项关闭回退原方案：

| 配置 | 默认 | 说明 |
| --- | --- | --- |
| `ENABLE_ADAPTIVE_EXPOSURE` | `True` | 自适应 gamma 曝光，替代默认 CLAHE |
| `ENABLE_HUNGARIAN_MATCHING` | `True` | 匈牙利多帧融合；`False` 回退贪心投票融合 |
| `ENABLE_DEPTH_CONNECTED_COMPONENTS` | `True` | 深度连通域估计框内物体数量 |
| `ENABLE_UNKNOWN_TEXT_DETECTION` | `True` | MSER + OCR 兜底未知物书籍 |
| `ENABLE_PHOTO_DEPTH_EDGE_FILTER` | `True` | 照片 / 平面干扰过滤 |
| `PHOTO_PER_TABLE` | `3` | 非旋转台每桌连拍帧数 |
| `ROTATE_TABLE_FRAMES` | `10` | 旋转台连拍帧数 |
| `ROTATE_TABLE_GAP` | `0.6` | 旋转台帧间隔（秒） |
| `ROTATE_WAIT_TIME` | `6.5` | 云台转动后等待稳定时间（秒） |
| `DEPTH_MIN / DEPTH_MAX` | `300 / 3000` | 有效深度范围（mm） |
| `VOTE_MIN_HITS` | `2` | 多帧融合至少命中帧数 |

> 比赛前请以现场裁判盒 IP、桌号、轮次与最新规则为准，重新核对 `config.py`。

---

## 8. 模块说明

| 模块 | 职责 |
| --- | --- |
| `main.py` | 参数解析、桌台 / 帧调度、过滤流水线、融合与统计、异常兜底 |
| `config.py` | 常量、阈值、开关、类别加载与 `类别名 → 物品ID` 映射 |
| `cv_core.py` | `depth.raw` 读取、`ONNXDetector`（letterbox / 解码 / NMS）、贪心融合 |
| `depth_seg.py` | 深度 ROI 统计、Sobel 边缘计数、照片软惩罚、连通域计数 |
| `fusion.py` | 匈牙利匹配（代价矩阵 + 纯 numpy 指派）与投票输出 |
| `image_enhance.py` | 自适应曝光与 CLAHE |
| `ocr_refine.py` | 框内 OCR，瓜子 / 薯片 / 未知物类别修正 |
| `text_detect.py` | MSER 文字区域检测、与检测框去重、未知物 OCR |
| `judge_client.py` | 裁判盒 TCP 客户端与断线重连 |
| `result_io.py` | 结果文本拼装、文件名与落盘 |
| `capture_one.cpp` | Orbbec 彩色 + 深度采集，输出 `color.jpg` / `depth.raw` |

---

## 9. 开发与调试

- `python3 main.py --simulate --headless --debug --save-images`：离线全流程调试，可视化图存到 `debug_frames/`；
- 单帧深度 / 检测问题可结合 `--debug` 输出的 `depth / var / valid_ratio / edges` 定位；
- 新增类别：在 `classes.txt` 增加类别名，并在 `config.py` 的 `_PRESET_RAW` 补充对应物品 ID；
- 重构变更背景与策略取舍见 [`CHANGELOG.md`](CHANGELOG.md)。

---

## 10. 说明

本项目仅用于 RoboCup 先进视觉赛项学习与比赛交流，代码中包含参赛队伍与现场网络配置，请勿用于商业用途。模型权重 `best.onnx` 与相机采集二进制 `capture_one` 因体积 / 平台原因未包含在仓库中，需按第 4 节自行准备。
