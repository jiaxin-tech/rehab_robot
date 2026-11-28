# 无预设时长拖动采路径：验证记录

2026-11-28。分支`paper-personalized-load`。本轮完成只读录制的手动结束机制，以及保留6D位姿的无执行时间路径导出；未改90秒空载曲线、运动阈值或刚性连接自动执行阻止。

## 软件验证

```powershell
& 'D:\rehab_robot\.venv\Scripts\python.exe' -m pytest -c pytest-core.ini -q tests/test_record_rehab_trajectory.py tests/test_extract_drag_path.py tests/test_record_drag_path.py tests/test_preview_recorded_trajectory.py
```

结果：61 passed，74.33s。覆盖旧定时入口兼容、手动正常结束与取消区分、容量有界且超限不冒充完成、读取及清理失败留档、可选机器人元数据失败不阻断原始采集，以及新入口的端到端录制和导出。

几何测试覆盖停留去重、纯转动、Euler±π跨界、回程/闭环与段尾保留、无效点/时间异常/帧号断跳分段、段内弧长重置、静止不冒充路径、原始SHA验证和旧输出拒绝覆盖。同一组位姿用不同录制速度得到相同路径CSV，路径不含执行时间字段。

测试用替代状态接口，未连接控制器或假腿。读取接口之外的控制操作会在测试中报错。CSV原始时间保留供质量诊断，不用于指定运动时间。

## 已有真实文件的离线试跑

对11月15日旧空载原始示教执行一次新提取器，得到1段、2645点；见[示例目录](../../results/manual_lab/20261128_drag_path_export_old_empty_01/README.md)。源录制保持原始SHA，输出3D路径与点序朝向图均已查看，物理比例及标题正常。该结果不代表新连接安装已录制、拖动报警已修复或带腿运动已验收。

现场入口为根目录`record_drag_path.cmd`，步骤见[操作流程](../DRAG_PATH_CAPTURE_WORKFLOW.md)。默认空间去重位置1mm/朝向0.5度，仅影响另存的路径密度；手动录制容量默认250000条原始行和事件，超限保留失败。所有输出均`ready_for_replay=false`，后续时间规划独立进行。

## 推送前整合现场回传

远端新增`e9084229`的[旧电脑工具读取报告](../../results/manual_lab/robot_setup_20261128T130018Z_1f1ba266/robot_setup.json)已保留并整合。该报告为CAPTURE_INCOMPLETE：命名g_tool_2存在、缓存状态有效，但若干Frame矩阵字段校验未通过，不能写成完整标定。新采路径入口使用状态录制接口和可选的起始元数据，不依赖这个独立读取报告为COMPLETE；本轮没有替该问题补造矩阵或发运动验证。整合仅新增现场数据，没有改动已通过检查的采路径代码。
