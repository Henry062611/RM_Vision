# RM_Vision

RobotMaster 装甲板视觉识别与瞄准工程。核心代码为 C++17 / CMake；训练模型导出仅使用可选 Python 脚本。项目可直接作为 VS2022 的 CMake Folder 打开，也可在 Ubuntu 上以 Ninja 构建。

## 模块

| 模块 | 职责 |
|---|---|
| `armor` | ONNX Runtime 运行 YOLO 检测器取得 ROI；在 ROI 内执行颜色差分、灯条筛选、配对与几何打分；神经网络不可用时自动回退到传统 CV。 |
| `pose` | 依据小/大装甲板真实尺寸和四角像素坐标执行 `solvePnP(IPPE)`，输出相机坐标系三维位姿与重投影误差。 |
| `predict` | 由时间相邻 PnP 结果估计目标速度；迭代计算飞行时间、延迟提前量和重力下坠补偿，输出云台 `yaw` 与 `pitch`。 |
| `pipeline` | 串联检测、PnP 和预测，提供帧级结果和调试绘制。 |

坐标约定：OpenCV 相机坐标 `x` 向右、`y` 向下、`z` 向前；输出 `yaw` 向右为正，`pitch` 向上为正。所有物理长度为米。

## 模型

默认配置期望：

`E:/workspace/yolo/runs/detect/runs/train/armor_exp/weights/best.onnx`

你提供的目录通常只有 `best.pt`。执行以下操作将其导出为 ONNX（在有 Ultralytics Python 环境时）：

```powershell
cd E:\workspace\RM_Vision
python scripts\export_onnx.py
```

若输出位置不同，修改 `config/vision.yaml` 的 `detector.model_path` 或在程序第三个参数传入模型路径。当前后处理兼容 Ultralytics YOLOv8 的标准 ONNX 输出 `[1, 4+classes, anchors]`；其他导出格式应在 `src/armor/onnx_detector.cpp` 中适配。

## Windows / VS2022

项目已按 `E:\workspace\props` 的配置预设：OpenCV 为 `D:\OpenCV\opencv\build`，ONNX Runtime 为 `E:\workspace\libs\onnxruntime-1.28.0`。

```powershell
cd E:\workspace\RM_Vision
cmake --preset windows-vs2022
cmake --build --preset windows-debug
ctest --preset windows-test --output-on-failure
```

也可以在 VS2022 中选择 **File → Open → Folder**，打开 `E:\workspace\RM_Vision`，然后选择 `windows-vs2022` 预设。运行时应将 OpenCV 和 ONNX Runtime 的 DLL 目录放入 `PATH`，例如：

```powershell
$env:PATH = "D:\OpenCV\opencv\build\x64\vc16\bin;E:\workspace\libs\onnxruntime-1.28.0\lib;$env:PATH"
.\out\build\windows-vs2022\Debug\rm_vision_app.exe 0 config\vision.yaml
```

构建会自动将匹配的 ONNX Runtime DLL 放到 EXE 旁，避免被系统中旧版本的 `onnxruntime.dll` 覆盖。无图形界面的推理冒烟运行可设置 `RMV_HEADLESS=1`。

## Ubuntu

先安装 OpenCV、CMake、Ninja 和适配架构的 ONNX Runtime 开发包。若 ONNX Runtime 不是系统安装位置，设置 `ONNXRUNTIME_ROOT`：

```bash
sudo apt install libopencv-dev cmake ninja-build
cmake --preset ubuntu-ninja -DONNXRUNTIME_ROOT=/opt/onnxruntime
cmake --build --preset ubuntu-release
ctest --preset ubuntu-test --output-on-failure
./out/build/ubuntu-ninja/rm_vision_app 0 config/vision.yaml /path/to/best.onnx
```

仅验证传统 CV / PnP / 弹道算法时，可关闭推理运行时：

```bash
cmake -S . -B out/minimal -DRMV_ENABLE_ONNXRUNTIME=OFF
cmake --build out/minimal
```

## 标定与接入清单

`config/vision.yaml` 内参和外参当前为假设值，只能用于软件联调。上车前至少完成：

1. 用棋盘格或 ChArUco 标定并替换 `camera_matrix`、`distortion`。
2. 实测相机光心到弹轴的三维平移，替换 `camera_to_barrel`。
3. 实测小/大装甲板尺寸、弹速、系统延迟，并调整相应配置。
4. 用真实录像调整 `enemy_color`、`light_threshold`、YOLO 置信度和 NMS 阈值。
5. 将云台控制器接到 `FrameResult::aim.yaw_deg` 与 `pitch_deg`，并在通信层加入角度限幅、状态机和失目标保护。
