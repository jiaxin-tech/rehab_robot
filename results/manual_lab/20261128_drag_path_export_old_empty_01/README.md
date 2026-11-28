# 拖动采路径程序：旧空载记录的离线导出示例

本目录来自2026-11-15的旧空载原始示教`results/manual_lab/20261115_143705/drag_teach_01`，不是11月28日的新带腿录制。原始录制未修改，本次未连接设备或下发运动。

使用`python -m scripts.extract_drag_path --session results/manual_lab/20261115_143705/drag_teach_01 --output-dir results/manual_lab/20261128_drag_path_export_old_empty_01`离线提取，默认位置1mm或姿态0.5度保留一个点。结果为1个连续段、2645个空间点，`geometry_reviewable=true`，仅表示可进一步审查几何。

`path_points.csv`保留原顺序、位置、原始姿态、四元数与段内几何弧长，没有执行时间列。旧录制的快慢和停留未转成新执行节奏；`timing_assigned=false`、`ready_for_replay=false`。这里没有平滑、缩放、路径改形或自动回放。

![旧空载示例：仅空间路径](path_3d.png)

![旧空载示例：朝向随点序变化](orientation_by_point.png)

来源与输出哈希、有效点与段信息见[geometry_summary.json](geometry_summary.json)。新现场操作见[拖动采路径流程](../../../docs/DRAG_PATH_CAPTURE_WORKFLOW.md)。
