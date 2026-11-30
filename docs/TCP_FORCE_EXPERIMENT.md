# 解析TCP受力学习器实现参考

更新：2026-11-30。本文说明现有 `independent_tcp + tcp_force` 的代码接口，供维护和离线回归使用。当前论文已转向[形状与节奏联合设计](JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md)，旧解析学习器尚未升级为新六维带腿流程。本页不提供直接启动负载运动的命令。

## 生成与测量

`control/independent_tcp_trajectory.py`按当前起点、绝对最高Z和水平位移，用七次函数生成固定朝向的直线前行、停留与原路返回；它不是示教轨迹。训练特征为水平位移、限速重定时后的前行时间和返回时间。实际延时进入特征，不能使用名义时间冒充。

训练仅使用机器人实际位姿、六维受力与时间。可选假腿采集用于台架验证和保护，不进入学习器；这不等于机器人任务完成就证明肢体ROM。工具/负载补偿、无接触偏置、固定受力坐标和参考点仍需验证。

两个运动分支分别用原始有效时序计算力、力矩模长的时间RMS，再等权平均：

```text
load_score = 0.5 × (F_rms / max_force_n + M_rms / max_torque_nm)
force_peak_fraction = 全周期最大力模长 / max_force_n
torque_peak_fraction = 全周期最大力矩模长 / max_torque_nm
```

完整周期峰值包含停留。缺失、失效、过大间隔、覆盖不足、实际轨迹不完整或物理限值超出时拒绝负荷标签。仅在区间边界插值，不先降采样成命令点，不把无效数据填零。该分数是工程机械负荷，不是关节力矩、绑带纯张力、皮肤压力或舒适度量表。

## 模型与候选

`scripts/tcp_force_training.py`为三个输出分别复用Matérn-5/2 GP：`load_score`、力峰值分数、力矩峰值分数。以首轮输出为常数基线，按配置设置特征尺度、长度尺度、噪声和幅值下限；没有自动辨识患者参数或六参数物理先验。

未试候选先经过任务与运动审核，再以模型可行性分数筛选，以期望改进乘该分数选择。两项边际分数采用联合界 `max(0,pF+pM-1)`，不是简单相乘，也不是已经校准的临床安全概率。预算、候选耗尽、无可选项或乐观改善不足可停止；推荐取已测最优，再做独立评价。

`config/experiment.json`中的80/80、100/80、80/100秒是旧解析先导，周期分别164/184/184秒；`paper_personalized_load.template.json`提出80/80、70/90、90/70秒固定164秒目录，仅供审核。保守重定时后周期变化则拒绝固定周期比较，不能放宽限速。模板的安装身份、补偿与偏置不完整，不可当作已验收物理协议。

## 会话接口和账本

`lab_session.py`负责check、observe、prepare、run、repeat、analyze与complete。prepare冻结配置、起点、目录和完整计划；run前登记尝试，完整有效的带载解析TCP回合结束后自动训练，旧字段 `training.enabled=false` 不是这个分支的训练总开关。空载不训练。

`repeat --trained`使用模型推荐准备下一自适应候选；`repeat --evaluation`保留候选ID做独立评价，不更新GP或建议下一搜索。两者不靠改候选ID互换用途。失败、未完成和评价全部计账，STOP和失败封闭后不能从成功父节点旁路继续；不同安装、机械条件或任务版本不混合历史。

| 文件 | 用途 |
|---|---|
| `tcp_trajectory.csv`、`tcp_plan.json`、`tcp_safety.json` | 完整计划、时间和约束 |
| `tcp_force_binding.json` | 目录、实际特征及绑定信息 |
| `prepared_config.json`、`round_status.json` | 冻结配置、状态与阻断 |
| `dispatch.csv`、`robot/` | 实际派发、状态、原始受力及清理 |
| `tcp_force_training.json`、`pretrial_prediction.json` | 训练、运动前预测、来源与代码哈希 |
| `force_trial_ledger.json`、`force_attempt.json` | 全部成本、自适应和独立评价身份 |
| `leg/`、`passive_response.*` | 独立台架证据，不作为模型输入 |

## 与新联合方案的区别

新方案输入为形状类别与两个时钟系数，需要三阶段审核、可变朝向执行、时间及进度双指标和类别GP。现有三维特征不能自动代表这些变量。新研究签名应绑定完整模板库、任务、时钟、标定和指标版本；不把旧解析数据直接混入新GP历史。

历史六参数、IK/JᵀF仅是需要已知几何与平面点力假设的离线对照，不能在未知姿态条件下填写猜测值部署，也不重命名原参数为末端参数。原始资料与移除说明见[历史索引](HISTORY.md)；当前现场入口见[总手册](NEXT_LAB_OPERATIONS.md)。
