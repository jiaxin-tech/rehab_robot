# 代码地图

更新：2026-11-30。这里区分当前实现与[联合优化计划](JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md)。论文设计尚未自动接入现场代码。

## 当前入口与调用关系

```mermaid
flowchart TD
    D[record_drag_path.cmd] --> RP[scripts.record_drag_path]
    RP --> RR[scripts.record_rehab_trajectory]
    RR --> EP[scripts.extract_drag_path]
    EP --> P[scripts.polish_drag_path 离线6D几何]
    L[scripts.lab_session] --> A[collection 采集与时序]
    L --> C[control 规划 准备与任务审核]
    C --> H[hardware SDK与调度]
    A --> M[measurement_validation 原始数据审核]
    M --> T[scripts.tcp_force_training 旧独立TCP学习]
    T --> G[experiment_algorithm GP与候选决策]
```

采路径和几何整理不发送运动。`lab_session`的`observe`只观测，`prepare`读取起点并准备计划，显式`run --live`才进入真实运动。当前可变朝向6D路径不具备自动回放入口，刚性连接阻止保留。

## 模块职责

| 目录或模块 | 当前职责 |
|---|---|
| `config/` | 现场配置、历史空载模板、解析任务候选；模板不是运动批准 |
| `collection/` | 状态缓存、独立受力查询进程、ADS、日志和时龄审核 |
| `hardware/` | SDK适配、实时目标调度、调试控制台与受力接口 |
| `control/independent_tcp_trajectory.py` | 解析端点生成、固定朝向、七次往返 |
| `control/taught_tcp_trajectory.py` | 旧示教位置派生的分段固定朝向轨迹 |
| `control/continuous_taught_trajectory.py` | 旧派生形状的连续90秒空载几何和弧长时钟 |
| `control/execution_preflight.py`及`safety/` | 起点、运动范围、物理限值与执行条件 |
| `measurement_validation/robot_execution.py` | 实际派发、跟踪、周期、受力覆盖与清理审核 |
| `measurement_validation/wrench_endpoints.py` | 有效原始时序的时间RMS；未实现新进度指标 |
| `measurement_validation/force_trial_ledger.py` | 执行前计账、失败成本、独立评价与STOP |
| `scripts/tcp_force_training.py` | 仅旧`independent_tcp`的受力候选学习，不支持新形状类别/二维时钟 |
| `scripts/manual_leg_check.py`、`diagnose_leg_capture.py` | 假腿只读映射与采样诊断，不写驱动参数 |
| `scripts/review_*` | 对已存记录复算；保留空载与静止证据的复现入口 |
| `experiment_algorithm/` | 通用GP/EI工具及原六参数离线对照 |
| `lower_limb_sim/`、`external_simulation/` | 原参考、力学和仿真复现；仍被当前导入链使用 |
| `utils/assets.py` | 原数据/模型ZIP读取及原会话归档接口 |
| `tests/` | 离线模拟、故障注入、几何及证据检查，统一自动发现 |
| `paper/current/` | 唯一论文工作稿及排版工具，非设备入口 |

## 为什么保留旧模型代码

`lab_session`、`execution_preflight`和`capture_start_anchor`仍通过`run_robot_trajectory_export`导入旧参考链；该链依赖重定时、动力学、几何审核和绘图。`tcp_force_training`复用`surrogate`，后者仍加载原模型和公共MuJoCo资产。直接删旧目录会使当前入口无法导入。

后续可把通用常量、载入与审核函数从旧导出器剥离，再考虑进一步删减。这是需要回归的重构，不能用删除目录替代。原六参数只作有条件离线对照，说明见[离线适配边界](PASSIVE_TRAINING.md)。

## 已删除与输出约定

过时的`audit_paper_evidence.py`固定来源清单与旧快照已删除，现行证据看[结果索引](RESULTS_INDEX.md)及原会话摘要。一次性`run_hold_diagnostic.py`不再作为入口，所属历史数据仍在[归档](../data/README.md)。

新现场会话存`results/manual_lab/`，保存原始数据、计划、派发、状态和复核；不覆盖已归档会话。缓存、排版页图和合成测试输出存`.cache/`，不进入论文实验样本。
