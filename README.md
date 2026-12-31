# 单臂假腿辅助运动与末端负荷适配

当前分支为`paper-personalized-load`。论文研究路径形状与节奏的条件适配，直接终点是机械负荷；尚无完整带腿联合优化或人体舒适度结果。

## 从这里开始

| 要做的事 | 入口 |
|---|---|
| 看最新论文 | [中文稿](paper/current/中文论文_六维路径重建与负荷评价.docx)、[English manuscript](paper/current/English_Manuscript_Pose_Paths_and_Endpoint_Loads.docx)、[结果与复现](paper/current/README.md) |
| 安排下一次实验 | [合作同学做实验，项目发起人负责算法与离线分析](paper/current/next_visit.md)、[试次登记表](paper/current/trial_log_template.csv) |
| 查看完整实验设计 | [实验规划 Word](paper/current/后续实验规划_至20270115.docx)、[原方案与对照设计](paper/current/experiment_plan.md) |
| 看当前研究与开发顺序 | [当前工作流](docs/CURRENT_WORKFLOW.md)、[联合轨迹设计](docs/JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md) |
| 去实验室操作 | [现场总手册](docs/NEXT_LAB_OPERATIONS.md) |
| 查代码 | [代码地图](docs/CODE_MAP.md) |
| 查已有结果 | [结果索引](docs/RESULTS_INDEX.md) |
| 找全部文档或旧版本 | [文档索引](docs/INDEX.md)、[历史说明](docs/HISTORY.md) |

## 当前事实

- 最新拖动记录已有24143条有效状态、2502个空间位姿，轻修后4008点；保留位置与朝向，尚未分配执行时间或自动回放。见[处理结果](results/manual_lab/20261129_drag_path_polished_v1/README.md)。
- 90秒固定朝向空载运动已完整执行，位置RMS约1.5385mm；受力有两处约0.24秒缺口，不能作为完整负荷比较样本。它来自旧示教位置形状的派生重建，与新6D路径不同。
- 连接后10秒静止观测已有501条有效受力，未运动；假腿ADS在另一轮219帧后超时，尚缺最新成功复测。
- 两条示教的最高点相差88.00 mm，尚未构成同任务对照。两条路径在同一编辑预算下分别选择平滑强度1和10。二维时钟和三阶段时间及进度指标已有离线复算。可变朝向带腿执行、合格形状库和联合训练待验证或开发，现有学习器只支持旧`independent_tcp`任务。

当前机械臂刚性接近膝小腿。固定朝向空载曲线不能直接用于带腿回放；驱动限位、工具定义和安装按[现场总手册](docs/NEXT_LAB_OPERATIONS.md)核对。

## 常用入口

在已有项目Python环境中，录制空间路径可使用`record_drag_path.cmd`，步骤见[采路径说明](docs/DRAG_PATH_CAPTURE_WORKFLOW.md)。它只读取，不切拖动模式或使能，也不执行路径。`read_robot_setup.cmd`是独立只读诊断，说明见[工具与坐标读取](docs/ROBOT_SETUP_READBACK_WORKFLOW.md)。

全部离线回归：

```powershell
.\.venv\Scripts\python.exe -m pytest -c pytest-core.ini -q
```

测试统一发现`tests/`，不再维护易漏项的文件白名单。测试通过不代表实机运动、负荷优化或临床结果。

## 数据与旧文件

`results/manual_lab/`保留当前来源、原始数据和日期复核。早期真实/失败/诊断会话已无损合并到[data归档](data/README.md)，旧测试锚点独立存放在`tests/fixtures/`。原始记录不因旧方案失效而改写为成功。

仓库只保留`paper/current/`作为论文工作目录。旧初稿、过期手册及历史测试XML可按[历史说明](docs/HISTORY.md)从Git恢复，不复制成多套现行入口。实验室工作截止日期为2027年1月15日。
