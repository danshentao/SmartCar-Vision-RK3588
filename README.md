# SmartCar Vision · RK3588

智能车比赛的上位机视觉系统，运行在 Orange Pi 5 上。系统从共享内存读取赛道画面，用蓝色箭头构建巡线参考路径，结合障碍物位置和路牌语义选择目标点，再通过串口把 `target_x` 发给 TC264。

[视觉主程序](myproject_python/gold_lattice_avoid_debug_window_decoupled_npu_3fps_v365_obstacle_priority_ocr_ppocrv6.py) · [路牌识别](Give-YT-OCR-PP-OCRv6-tiny-det-small-rec-rknn210) · [文心判路](myproject_python/wenxin_api_example.py) · [测试用例](myproject_python/tests)

## 从画面到转向目标

```mermaid
flowchart LR
    A[共享内存帧] --> B[蓝色箭头提取]
    B --> C[MST 巡线参考路径]
    A --> D[PP-YOLOE 目标检测]
    D -->|障碍物| E[Lattice 避障]
    C --> E
    D -->|路牌框| F[裁剪放大与 PP-OCRv6]
    F --> G[文心语义判路]
    G --> H[路径选择与目标融合]
    E --> H
    C --> H
    H --> I[TC264 串口]
```

| 模块 | 实现 |
| --- | --- |
| 巡线 | [蓝色二值化](myproject_python/blue_arrow_binary.py)提取候选区域，[MST 路径](myproject_python/mst_pipeline.py)连接中心点，[跟踪误差](myproject_python/tracking_error_math.py)辅助计算前瞻目标。 |
| 物体识别 | [PP-YOLOE 推理](myproject_python/ppyoloe_model1_runtime.py)与[障碍识别](myproject_python/obstacle_recognition.py)处理检测结果。检测和 OCR 可分配到不同 NPU 核心。 |
| 避障 | 主程序沿参考路径生成横向偏移候选，结合障碍物、边界、平滑度和换边代价选择路径。 |
| 路牌 | 根据检测框外扩裁剪，使用 tiny_det 和 small_rec 识别文字。主程序调用 `ernie-4.5-turbo-128k` 判断方向。 |
| 调试 | Web 预览显示检测框、候选路径和最终目标，可对照 `line_target_x`、`lattice_target_x` 和 `override_source` 排查控制来源。 |

本赛道约定直道为左侧分支（`1`），弯道为右侧分支（`0`），方向未知为 `-1`。检查判路结果时，`source=wenxin` 表示采用了文心返回的方向，`local_fallback` 表示使用了本地回退逻辑。

## 在开发板上检查环境

使用 Linux、Python 3、NumPy、OpenCV 和与开发板驱动匹配的 RKNN Toolkit Lite2。运行前准备好共享内存图像源 `shm_ar_video` 及串口设备。仓库包含上位机源码、OCR 字典、16 个模型文件和检测类别表。可在仓库根目录运行 `sha256sum -c SHA256SUMS` 核对模型和类别表。采集进程与下位机固件需另行准备。

1. 按 [检测配置](myproject_python/model_runtime_config.py) 设置检测模型和匹配的 `coco.names`。
2. 使用仓库中已提供的 [PP-OCRv6 模型目录](Give-YT-OCR-PP-OCRv6-tiny-det-small-rec-rknn210/models)，保留与识别模型匹配的字典。
3. 在运行环境中设置 `QIANFAN_API_KEY`。从仓库根目录执行以下命令查看参数。

```bash
cd myproject_python
python3 gold_lattice_avoid_debug_window_decoupled_npu_3fps_v365_obstacle_priority_ocr_ppocrv6.py --help
```

部署目录与原机不同，可用 `--project-dir` 和 `--board-ocr-rknn-dir` 指定主程序目录和 PP-OCRv6 目录。调试时可加 `--tc264-rx-only` 关闭目标发送。

## 版本说明

本仓库以 v365 PP-OCRv6 入口为主。`Give-YT-OCR` 和 `Give-YT-OCR-toolkit210_20260715` 保留早期 OCR 实验。部分历史启动脚本和 v366 检查工具引用了未收录的旧版主程序。
